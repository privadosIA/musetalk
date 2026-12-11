using MuseTalk.Core.Blend;
using MuseTalk.Core.Face;
using MuseTalk.Core.Video;
using MuseTalk.Tests.Support;
using Xunit.Abstractions;

namespace MuseTalk.Tests.Blend;

public class BlendTests(ITestOutputHelper output)
{
    // ---------------------------------------------------------------- without fixtures
    [Fact]
    public void The_crop_box_is_square_centred_and_one_and_a_half_times_the_larger_side()
    {
        // 200 x 100 box at (100, 50): centre (200, 100), s = int(200 // 2 * 1.5) = 150
        Assert.Equal(new FaceBox(50, -50, 350, 250), FaceBlender.CropBox(new FaceBox(100, 50, 300, 150)));
        // integer arithmetic as in Python: centre (101 + 300) // 2 = 200, s = int(199 // 2 * 1.5) = int(99 * 1.5) = 148
        Assert.Equal(new FaceBox(52, 52, 348, 348), FaceBlender.CropBox(new FaceBox(101, 101, 300, 300)));
    }

    [Fact]
    public void The_margin_is_added_below_up_to_the_frame()
    {
        Assert.Equal(410, FaceBlender.WithMargin(new FaceBox(0, 0, 100, 400), 1000).Y2);
        Assert.Equal(405, FaceBlender.WithMargin(new FaceBox(0, 0, 100, 400), 405).Y2);
    }

    [Fact]
    public void Bilinear_keeps_flat_images_flat_and_a_same_size_resize_unchanged_and_halves_a_gradient()
    {
        var flat = Enumerable.Repeat((byte)90, 10 * 6 * 3).ToArray();
        Assert.All(ImageOps.ResizeBilinear(flat, 10, 6, 23, 17), v => Assert.Equal(90, v));
        var random = new byte[8 * 8 * 3];
        new Random(2).NextBytes(random);
        Assert.Equal(random, ImageOps.ResizeBilinear(random, 8, 8, 8, 8));

        // a horizontal ramp 0, 100 over two pixels doubled to four: positions -0.25, 0.25, 0.75, 1.25 -> 0, 25, 75, 100
        var ramp = new byte[] { 0, 0, 0, 100, 100, 100 };
        var up = ImageOps.ResizeBilinear(ramp, 2, 1, 4, 1);
        Assert.Equal(new byte[] { 0, 0, 0, 25, 25, 25, 75, 75, 75, 100, 100, 100 }, up);
    }

    [Fact]
    public void The_blur_keeps_a_flat_mask_flat_and_spreads_an_edge_symmetrically()
    {
        var flat = Enumerable.Repeat((byte)255, 40 * 40).ToArray();
        Assert.All(ImageOps.GaussianBlur(flat, 40, 40, 9), v => Assert.Equal(255, v));
        var edge = new byte[40 * 40];
        for (var y = 0; y < 40; y++) for (var x = 20; x < 40; x++) edge[y * 40 + x] = 255;
        var blurred = ImageOps.GaussianBlur(edge, 40, 40, 9);
        Assert.InRange(blurred[20 * 40 + 19] + blurred[20 * 40 + 20], 253, 257); // the two pixels at the edge add up to about 255
        Assert.True(blurred[20 * 40 + 10] < 5 && blurred[20 * 40 + 30] > 250);
    }

    [Fact]
    public void Feathering_keeps_only_the_lower_half_inside_the_face_box()
    {
        const int size = 200;
        var crop = new FaceBox(1000, 1000, 1000 + size, 1000 + size);
        var everything = Enumerable.Repeat((byte)255, size * size).ToArray();
        // a face box spanning the middle of the crop: columns 50..150, rows 60..190 of the crop
        var mask = FaceBlender.Feather(everything, new FaceBox(1050, 1060, 1150, 1190), crop);
        Assert.Equal(0, mask[30 * size + 100]);          // above the box
        Assert.Equal(0, mask[80 * size + 100]);          // inside the box but in the upper half (rows < 100), also after the blur's reach
        Assert.Equal(255, mask[150 * size + 100]);       // lower half, inside the box
        Assert.Equal(0, mask[150 * size + 10]);          // left of the box
    }

    [Fact]
    public void Blending_changes_only_the_pixels_the_mask_and_the_box_reach()
    {
        var frame = new RgbFrame(Enumerable.Repeat((byte)50, 300 * 300 * 3).ToArray(), 300, 300);
        var generated = new RgbFrame(Enumerable.Repeat((byte)200, 256 * 256 * 3).ToArray(), 256, 256);
        var box = new FaceBox(100, 100, 200, 200);
        var crop = new FaceBox(50, 50, 250, 250);
        var mask = new byte[200 * 200];
        for (var y = 100; y < 150; y++) for (var x = 0; x < 200; x++) mask[y * 200 + x] = 255; // rows 150..199 of the frame, columns anywhere
        var result = FaceBlender.Blend(frame, generated, box, crop, mask);

        byte At(int x, int y) => result.Data[(y * 300 + x) * 3];
        Assert.Equal(200, At(150, 160));   // in the box and the mask
        Assert.Equal(50, At(150, 120));    // in the box, mask 0
        Assert.Equal(50, At(80, 160));     // in the mask, outside the box
        Assert.Equal(50, frame.Data[(160 * 300 + 150) * 3]); // the input is untouched
    }

    [Fact]
    public void A_half_mask_gives_the_pil_mix()
    {
        // PIL: 50 * (255 - 128) + 200 * 128 + 128 = 32078; ((32078 >> 8) + 32078) >> 8 = (125 + 32078) >> 8 = 125 (the exact mix is 125.3)
        var frame = new RgbFrame(Enumerable.Repeat((byte)50, 20 * 20 * 3).ToArray(), 20, 20);
        var generated = new RgbFrame(Enumerable.Repeat((byte)200, 256 * 256 * 3).ToArray(), 256, 256);
        var result = FaceBlender.Blend(frame, generated, new FaceBox(0, 0, 20, 20), new FaceBox(0, 0, 20, 20), Enumerable.Repeat((byte)128, 400).ToArray());
        Assert.All(result.Data, v => Assert.Equal(125, v));
    }

    // ---------------------------------------------------------------- with the fixtures: the original's boxes, faces and masks fed in
    private static int[] Kept() => NpyReader.Read(Fixtures.Path("cpu-fp32/frame_indices.npy")).Data.Select(v => (int)v).ToArray();

    private static float[] BlendRow(NpyArray blendBoxes, int frame) => blendBoxes.Data.AsSpan(frame * 12, 12).ToArray();

    [RequiresFixtures("clip.mp4", "cpu-fp32/frame_indices.npy", "cpu-fp32/blend_boxes.npy", "cpu-fp32/boxes_original.npy")]
    public void The_crop_boxes_and_the_face_boxes_equal_the_originals()
    {
        var blend = NpyReader.Read(Fixtures.Path("cpu-fp32/blend_boxes.npy")); // x_s y_s x_e y_e | x1 y1 x2 y2 (with margin) | xa ya xb yb
        var boxes = NpyReader.Read(Fixtures.Path("cpu-fp32/boxes_original.npy"));
        var clip = Fixtures.Path("clip.mp4");
        var height = FfmpegVideo.Probe(clip).Height;
        for (var f = 0; f < blend.Shape[0]; f++)
        {
            var row = BlendRow(blend, f);
            var raw = new FaceBox((int)boxes.Data[f * 4], (int)boxes.Data[f * 4 + 1], (int)boxes.Data[f * 4 + 2], (int)boxes.Data[f * 4 + 3]);
            var face = FaceBlender.WithMargin(raw, height);
            Assert.Equal(new FaceBox((int)row[4], (int)row[5], (int)row[6], (int)row[7]), face);
            Assert.Equal(new FaceBox((int)row[0], (int)row[1], (int)row[2], (int)row[3]), FaceBlender.CropBox(face));
        }
    }

    [RequiresFixtures("clip.mp4", "cpu-fp32/frame_indices.npy", "cpu-fp32/blend_boxes.npy", "cpu-fp32/boxes_original.npy")]
    public void Pasting_the_originals_face_through_the_originals_mask_gives_the_originals_final_frames()
    {
        var blend = NpyReader.Read(Fixtures.Path("cpu-fp32/blend_boxes.npy"));
        var clip = Fixtures.Path("clip.mp4");
        var frames = FfmpegVideo.ReadFrames(clip, FfmpegVideo.Probe(clip)).ToList();

        double worstLower = double.MaxValue, worstMouth = double.MaxValue;
        var largest = 0;
        foreach (var f in Kept())
        {
            var row = BlendRow(blend, f);
            FaceBox face = new((int)row[4], (int)row[5], (int)row[6], (int)row[7]), crop = new((int)row[0], (int)row[1], (int)row[2], (int)row[3]);
            var generated = Images.ReadPng(Fixtures.Path($"cpu-fp32/decoded/{f:D8}.png"));
            var maskImage = Images.ReadPng(Fixtures.Path($"cpu-fp32/masks/{f:D8}.png")); // 3 equal channels
            var mask = new byte[maskImage.Width * maskImage.Height];
            for (var i = 0; i < mask.Length; i++) mask[i] = maskImage.Data[i * 3];

            var ours = FaceBlender.Blend(frames[f], generated, face, crop, mask);
            var reference = Images.ReadPng(Fixtures.Path($"cpu-fp32/final_lower/{f:D8}.png"));
            int xa = (int)row[8], ya = (int)row[9], xb = (int)row[10], yb = (int)row[11];
            var lower = Region(ours, xa, ya, xb, yb);
            Assert.Equal((xb - xa, yb - ya), (reference.Width, reference.Height));
            worstLower = Math.Min(worstLower, Images.Psnr(lower, reference));

            // the mouth region: where the original's mask reaches at all (everything else is the input frame, identical on both sides)
            worstMouth = Math.Min(worstMouth, MaskedPsnr(lower, reference, Region(maskImage, xa - crop.X1, ya - crop.Y1, xb - crop.X1, yb - crop.Y1), out var largestHere));
            largest = Math.Max(largest, largestHere);
        }
        output.WriteLine($"original's face + original's mask, {Kept().Length} frames: worst PSNR of the lower half {worstLower:F1} dB, of the mask's reach {worstMouth:F1} dB, largest difference {largest} levels");
        Assert.True(worstMouth >= 32, $"worst PSNR in the mask's reach {worstMouth:F1} dB");
    }

    internal static RgbFrame Region(RgbFrame image, int x1, int y1, int x2, int y2)
    {
        var data = new byte[(x2 - x1) * (y2 - y1) * 3];
        for (var y = y1; y < y2; y++)
            Array.Copy(image.Data, (y * image.Width + x1) * 3, data, (y - y1) * (x2 - x1) * 3, (x2 - x1) * 3);
        return new RgbFrame(data, x2 - x1, y2 - y1);
    }

    /// <summary>PSNR over the pixels where <paramref name="mask"/> is above 0 (it is an RGB image of a one-channel mask).</summary>
    internal static double MaskedPsnr(RgbFrame a, RgbFrame b, RgbFrame mask, out int largest)
    {
        double squares = 0;
        long count = 0;
        largest = 0;
        for (var i = 0; i < a.Data.Length / 3; i++)
        {
            if (mask.Data[i * 3] == 0) continue;
            for (var c = 0; c < 3; c++) { var d = a.Data[i * 3 + c] - b.Data[i * 3 + c]; squares += d * d; largest = Math.Max(largest, Math.Abs(d)); }
            count += 3;
        }
        return squares == 0 ? double.PositiveInfinity : 10 * Math.Log10(255.0 * 255 * count / squares);
    }
}

public class ReplacementBlendTests(ITestOutputHelper output)
{
    private const string Detector = "face_detector_full_range.onnx", Landmarker = "face_landmarker.onnx";

    [Fact]
    public void Filling_a_polygon_and_taking_its_hull()
    {
        var image = new byte[10 * 10];
        LandmarkMask.Fill(image, 10, [(2, 2), (8, 2), (8, 6), (2, 6)], 255);
        Assert.Equal(6 * 4, image.Count(v => v == 255));       // columns 2..7, rows 2..5
        Assert.Equal(255, image[2 * 10 + 2]);
        Assert.Equal(0, image[6 * 10 + 5]);

        var hull = LandmarkMask.Hull([(0, 0), (4, 0), (4, 4), (0, 4), (2, 2), (1, 3)]);
        Assert.Equal(4, hull.Count); // the inner points are not on the hull
    }

    [RequiresFixtures("clip.mp4", "cpu-fp32/frame_indices.npy", "cpu-fp32/blend_boxes.npy", Models = [Detector, Landmarker])]
    public void The_landmark_mask_covers_what_the_originals_mask_covers()
    {
        var kept = NpyReader.Read(Fixtures.Path("cpu-fp32/frame_indices.npy")).Data.Select(v => (int)v).ToArray();
        var blend = NpyReader.Read(Fixtures.Path("cpu-fp32/blend_boxes.npy"));
        var clip = Fixtures.Path("clip.mp4");
        var frames = FfmpegVideo.ReadFrames(clip, FfmpegVideo.Probe(clip)).ToList();
        using var tracker = new FaceTracker(new BlazeFaceDetector(ModelPaths.Path(Detector)), new FaceLandmarker(ModelPaths.Path(Landmarker)));
        var landmarks = frames.Select(f => tracker.Process(f) ?? throw new Xunit.Sdk.XunitException("no face")).ToList();

        double worst = 1, sum = 0;
        foreach (var f in kept)
        {
            var row = blend.Data.AsSpan(f * 12, 12).ToArray();
            FaceBox face = new((int)row[4], (int)row[5], (int)row[6], (int)row[7]), crop = new((int)row[0], (int)row[1], (int)row[2], (int)row[3]);
            var ours = FaceBlender.Feather(LandmarkMask.Region(landmarks[f], face, crop), face, crop);
            var original = Images.ReadPng(Fixtures.Path($"cpu-fp32/masks/{f:D8}.png"));
            long inter = 0, union = 0;
            for (var i = 0; i < ours.Length; i++)
            {
                bool a = ours[i] > 127, b = original.Data[i * 3] > 127;
                if (a && b) inter++;
                if (a || b) union++;
            }
            var iou = inter / (double)union;
            worst = Math.Min(worst, iou);
            sum += iou;
        }
        output.WriteLine($"landmark mask against the original's, {kept.Length} frames, in the original's crop boxes: IoU mean {sum / kept.Length:F3}, worst {worst:F3}");
        Assert.True(sum / kept.Length >= 0.85, $"mean IoU {sum / kept.Length:F3}");
    }
}

public class EndToEndTests(ITestOutputHelper output)
{
    [RequiresFixtures("clip.mp4", "voice.wav", "cpu-fp32/frame_indices.npy", "cpu-fp32/blend_boxes.npy", "cpu-fp32/boxes_original.npy", "cpu-fp32/final_lower/00000000.png",
                      Models = [ReplacementChain.Detector, ReplacementChain.Landmarker, ReplacementChain.Whisper, ReplacementChain.VaeEnc, ReplacementChain.VaeDec, ReplacementChain.Unet])]
    public void The_whole_chain_with_the_replacements_against_the_originals_final_frames()
    {
        var chain = ReplacementChain.Instance;
        var kept = chain.Kept;
        var blend = NpyReader.Read(Fixtures.Path("cpu-fp32/blend_boxes.npy"));
        var boxes = NpyReader.Read(Fixtures.Path("cpu-fp32/boxes_original.npy"));
        var height = chain.Height;

        var fromOriginalBoxes = chain.Generate(i => new FaceBox((int)boxes.Data[kept[i] * 4], (int)boxes.Data[kept[i] * 4 + 1], (int)boxes.Data[kept[i] * 4 + 2], (int)boxes.Data[kept[i] * 4 + 3]));
        var fromReplacement = chain.Generate(i => FaceBoxRule.FromLandmarks(chain.Landmarks[kept[i]], 0)!.Value);

        double[] untouched = new double[kept.Length], networkOnly = new double[kept.Length], withLandmarkMask = new double[kept.Length], full = new double[kept.Length];
        var strips = new List<RgbFrame>();
        for (var i = 0; i < kept.Length; i++)
        {
            var f = kept[i];
            var frame = chain.Frames[f];
            var row = blend.Data.AsSpan(f * 12, 12).ToArray();
            FaceBox originalCrop = new((int)row[0], (int)row[1], (int)row[2], (int)row[3]);
            int xa = (int)row[8], ya = (int)row[9], xb = (int)row[10], yb = (int)row[11];
            var reference = Images.ReadPng(Fixtures.Path($"cpu-fp32/final_lower/{f:D8}.png"));
            var originalMask = Images.ReadPng(Fixtures.Path($"cpu-fp32/masks/{f:D8}.png"));
            var reach = BlendTests.Region(originalMask, xa - originalCrop.X1, ya - originalCrop.Y1, xb - originalCrop.X1, yb - originalCrop.Y1);

            // C: the original's boxes and mask, our network chain (the mean of the latents instead of the original's random sample)
            var maskBytes = new byte[originalMask.Width * originalMask.Height];
            for (var k = 0; k < maskBytes.Length; k++) maskBytes[k] = originalMask.Data[k * 3];
            var c = FaceBlender.Blend(frame, fromOriginalBoxes[i].Face, FaceBlender.WithMargin(fromOriginalBoxes[i].Box, height), originalCrop, maskBytes);
            var b = chain.BlendWithLandmarkMask(f, fromOriginalBoxes[i]);
            var a = chain.BlendWithLandmarkMask(f, fromReplacement[i]);

            var inputRegion = BlendTests.Region(frame, xa, ya, xb, yb);
            var cRegion = BlendTests.Region(c, xa, ya, xb, yb);
            var bRegion = BlendTests.Region(b, xa, ya, xb, yb);
            var aRegion = BlendTests.Region(a, xa, ya, xb, yb);
            untouched[i] = BlendTests.MaskedPsnr(inputRegion, reference, reach, out _);
            networkOnly[i] = BlendTests.MaskedPsnr(cRegion, reference, reach, out _);
            withLandmarkMask[i] = BlendTests.MaskedPsnr(bRegion, reference, reach, out _);
            full[i] = BlendTests.MaskedPsnr(aRegion, reference, reach, out _);
            if (i % 5 == 0) strips.Add(SideBySide(inputRegion, reference, cRegion, bRegion, aRegion));
        }

        output.WriteLine($"mouth region (where the original's mask reaches), {kept.Length} frames, PSNR against the original's final frames, mean (worst):");
        output.WriteLine($"  input frame untouched (closed mouth):                                     {untouched.Average():F1} dB ({untouched.Min():F1})");
        output.WriteLine($"  C: original's boxes and mask, our chain (mean of the latents):             {networkOnly.Average():F1} dB ({networkOnly.Min():F1})");
        output.WriteLine($"  B: original's boxes, landmark mask:                                       {withLandmarkMask.Average():F1} dB ({withLandmarkMask.Min():F1})");
        output.WriteLine($"  A: replacement landmarks, box and landmark mask (the real configuration): {full.Average():F1} dB ({full.Min():F1})");

        var root = new DirectoryInfo(AppContext.BaseDirectory);
        while (root is not null && !File.Exists(Path.Combine(root.FullName, "MuseTalk.Net.sln"))) root = root.Parent;
        var path = Path.Combine(root?.FullName ?? Path.GetTempPath(), "out", "blend-strip.png");
        PngWriter.Write(path, Stack(strips));
        output.WriteLine($"side-by-side strip, left to right: input | original | C | B | A: {path}");
        Assert.True(full.Average() >= 30, $"mean PSNR {full.Average():F1} dB is under the 30 dB target");
    }

    /// <summary>Images of the same height one next to the other, separated by a thin white line.</summary>
    internal static RgbFrame SideBySide(params RgbFrame[] parts)
    {
        const int gap = 4;
        var h = parts.Max(p => p.Height);
        var w = parts.Sum(p => p.Width) + gap * (parts.Length - 1);
        var data = new byte[w * h * 3];
        Array.Fill(data, (byte)255);
        var x0 = 0;
        foreach (var p in parts)
        {
            for (var y = 0; y < p.Height; y++) Array.Copy(p.Data, y * p.Width * 3, data, (y * w + x0) * 3, p.Width * 3);
            x0 += p.Width + gap;
        }
        return new RgbFrame(data, w, h);
    }

    internal static RgbFrame Stack(List<RgbFrame> rows)
    {
        const int gap = 4;
        var w = rows.Max(r => r.Width);
        var h = rows.Sum(r => r.Height) + gap * (rows.Count - 1);
        var data = new byte[w * h * 3];
        Array.Fill(data, (byte)255);
        var y0 = 0;
        foreach (var r in rows)
        {
            for (var y = 0; y < r.Height; y++) Array.Copy(r.Data, y * r.Width * 3, data, ((y0 + y) * w) * 3, r.Width * 3);
            y0 += r.Height + gap;
        }
        return new RgbFrame(data, w, h);
    }
}
