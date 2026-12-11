using MuseTalk.Core.Blend;
using MuseTalk.Core.Face;
using MuseTalk.Core.Video;
using MuseTalk.Tests.Support;
using Xunit.Abstractions;

namespace MuseTalk.Tests.Blend;

public class LipColorTests(ITestOutputHelper output)
{
    // ---------------------------------------------------------------- without models: a drawn mouth
    private static readonly (byte R, byte G, byte B) Skin = (120, 90, 80);

    /// <summary>Landmarks whose lip vertices lie on two ellipses around (100, 100): the outer 40 x 20, the inner 25 x 8; the rest at the origin.</summary>
    private static FaceLandmarks Mouth()
    {
        var x = new float[FaceLandmarks.Count];
        var y = new float[FaceLandmarks.Count];
        for (var i = 0; i < 20; i++)
        {
            var t = i * 2 * Math.PI / 20;
            x[LipColor.OuterLip[i]] = (float)(100 + 40 * Math.Cos(t)); y[LipColor.OuterLip[i]] = (float)(100 + 20 * Math.Sin(t));
            x[LipColor.InnerLip[i]] = (float)(100 + 25 * Math.Cos(t)); y[LipColor.InnerLip[i]] = (float)(100 + 8 * Math.Sin(t));
        }
        return new FaceLandmarks(x, y, new float[FaceLandmarks.Count], 1.0, new RotatedRect(100, 100, 100, 100, 0));
    }

    /// <summary>A 200 x 200 frame of skin with the ring between the ellipses in <paramref name="ring"/> and the inside in <paramref name="inside"/>.</summary>
    private static RgbFrame Frame((byte R, byte G, byte B) ring, (byte R, byte G, byte B) inside)
    {
        var data = new byte[200 * 200 * 3];
        for (var py = 0; py < 200; py++)
            for (var px = 0; px < 200; px++)
            {
                double dx = px + 0.5 - 100, dy = py + 0.5 - 100;
                var outer = dx * dx / (40.0 * 40) + dy * dy / (20.0 * 20) <= 1;
                var inner = dx * dx / (25.0 * 25) + dy * dy / (8.0 * 8) <= 1;
                var (r, g, b) = inner ? inside : outer ? ring : Skin;
                data[(py * 200 + px) * 3] = r; data[(py * 200 + px) * 3 + 1] = g; data[(py * 200 + px) * 3 + 2] = b;
            }
        return new RgbFrame(data, 200, 200);
    }

    [Fact]
    public void Lab_goes_there_and_back()
    {
        foreach (var (r, g, b) in new (byte, byte, byte)[] { (0, 0, 0), (255, 255, 255), (200, 90, 100), (12, 200, 40), (120, 90, 80), (255, 0, 0) })
        {
            var (l, a, bb) = Lab.FromRgb(r, g, b);
            var back = Lab.ToRgb(l, a, bb);
            Assert.InRange(Math.Abs(back.R - r) + Math.Abs(back.G - g) + Math.Abs(back.B - b), 0, 1);
        }
        Assert.Equal(100, Lab.FromRgb(255, 255, 255).L, 1);
        Assert.Equal(0, Lab.FromRgb(0, 0, 0).L, 3);
    }

    [Fact]
    public void Strength_zero_returns_the_frame_as_it_was_and_an_out_of_range_strength_is_refused()
    {
        var input = Frame((200, 90, 100), (60, 20, 30));
        var output = Frame((170, 110, 120), (240, 240, 240));
        var same = LipColor.Match(input, Mouth(), output, Mouth(), 0);
        Assert.Equal(output.Data, same.Data);
        Assert.NotSame(output.Data, same.Data);
        Assert.Throws<ArgumentOutOfRangeException>(() => LipColor.Match(input, Mouth(), output, Mouth(), 1.5));
    }

    [Fact]
    public void Full_strength_moves_the_ring_to_the_inputs_colour_and_half_strength_goes_halfway()
    {
        var input = Frame((200, 90, 100), (60, 20, 30));          // closed lips: darker inside
        var generated = Frame((170, 110, 120), (240, 240, 240));  // paler ring and an open mouth with teeth
        var want = LipColor.RingStatistics(input, Mouth())!.Value;
        var have = LipColor.RingStatistics(generated, Mouth())!.Value;
        Assert.True(Math.Abs(want.MeanA - have.MeanA) > 5, "the test needs a real colour difference");

        var full = LipColor.RingStatistics(LipColor.Match(input, Mouth(), generated, Mouth(), 1), Mouth())!.Value;
        Assert.InRange(full.MeanL, want.MeanL - 3, want.MeanL + 3);
        Assert.InRange(full.MeanA, want.MeanA - 3, want.MeanA + 3);
        Assert.InRange(full.MeanB, want.MeanB - 3, want.MeanB + 3);

        var half = LipColor.RingStatistics(LipColor.Match(input, Mouth(), generated, Mouth(), 0.5), Mouth())!.Value;
        Assert.InRange(half.MeanA, Math.Min(want.MeanA, have.MeanA) + 1, Math.Max(want.MeanA, have.MeanA) - 1);
        Assert.True(Math.Abs(half.MeanA - (want.MeanA + have.MeanA) / 2) < 4, $"half strength gave a* {half.MeanA:F1}, halfway is {(want.MeanA + have.MeanA) / 2:F1}");
    }

    [Fact]
    public void An_open_mouth_keeps_its_teeth_and_the_skin_around_is_left_alone()
    {
        var input = Frame((200, 90, 100), (60, 20, 30));
        var generated = Frame((170, 110, 120), (240, 240, 240));
        var matched = LipColor.Match(input, Mouth(), generated, Mouth(), 1);

        var (teethL, _, _) = Lab.FromRgb(matched.Data[(100 * 200 + 100) * 3], matched.Data[(100 * 200 + 100) * 3 + 1], matched.Data[(100 * 200 + 100) * 3 + 2]);
        Assert.True(teethL > 80, $"the teeth went to L {teethL:F0}: the open mouth was pulled towards the closed one");
        for (var i = 0; i < 3; i++) Assert.Equal(generated.Data[(5 * 200 + 5) * 3 + i], matched.Data[(5 * 200 + 5) * 3 + i]); // far from the lips: untouched
    }

    [Fact]
    public void A_contour_with_no_pixels_leaves_the_frame_alone()
    {
        var empty = new FaceLandmarks(new float[FaceLandmarks.Count], new float[FaceLandmarks.Count], new float[FaceLandmarks.Count], 1.0, default);
        var frame = Frame((170, 110, 120), (240, 240, 240));
        Assert.Null(LipColor.RingStatistics(frame, empty));
        Assert.Equal(frame.Data, LipColor.Match(frame, empty, frame, empty, 1).Data);
    }

    // ---------------------------------------------------------------- with the models and the fixtures
    [RequiresFixtures("clip.mp4", "voice.wav", "cpu-fp32/frame_indices.npy", "cpu-fp32/blend_boxes.npy", "cpu-fp32/boxes_original.npy",
                      Models = [ReplacementChain.Detector, ReplacementChain.Landmarker, ReplacementChain.Whisper, ReplacementChain.VaeEnc, ReplacementChain.VaeDec, ReplacementChain.Unet])]
    public void The_matched_lips_stay_within_the_inputs_own_frame_to_frame_variation()
    {
        var chain = ReplacementChain.Instance;
        using var landmarker = new FaceLandmarker(ModelPaths.Path(ReplacementChain.Landmarker));

        // the input's own variation: how much the mean Lab of its lip ring moves from one frame to the next, over the 50 frames
        var series = chain.Frames.Select((f, i) => LipColor.RingStatistics(f, chain.Landmarks[i])!.Value).ToList();
        double Variation(Func<LabStatistics, double> channel) => Enumerable.Range(1, series.Count - 1).Average(i => Math.Abs(channel(series[i]) - channel(series[i - 1])));
        double vl = Variation(s => s.MeanL), va = Variation(s => s.MeanA), vb = Variation(s => s.MeanB);

        double[] raw = new double[3], matched = new double[3], half = new double[3];
        var strips = new List<RgbFrame>();
        foreach (var (f, i) in chain.Kept.Select((f, i) => (f, i)))
        {
            var blended = chain.BlendWithLandmarkMask(f, chain.Replacement[i]);
            var outputLandmarks = landmarker.Run(blended, chain.Landmarks[f].Roi);
            var want = LipColor.RingStatistics(chain.Frames[f], chain.Landmarks[f])!.Value;

            LabStatistics Stats(RgbFrame frame) => LipColor.RingStatistics(frame, outputLandmarks)!.Value;
            void Add(double[] into, LabStatistics s) { into[0] += Math.Abs(s.MeanL - want.MeanL); into[1] += Math.Abs(s.MeanA - want.MeanA); into[2] += Math.Abs(s.MeanB - want.MeanB); }
            Add(raw, Stats(blended));
            var corrected = LipColor.Match(chain.Frames[f], chain.Landmarks[f], blended, outputLandmarks, 1);
            Add(matched, Stats(corrected));
            if (i % 5 == 0)
            {
                int cx = (int)outputLandmarks.X[0], cy = (int)((outputLandmarks.Y[0] + outputLandmarks.Y[17]) / 2);
                RgbFrame Around(RgbFrame frame) => BlendTests.Region(frame, cx - 130, cy - 70, cx + 130, cy + 70);
                strips.Add(EndToEndTests.SideBySide(Around(chain.Frames[f]), Around(blended), Around(corrected)));
            }
            Add(half, Stats(LipColor.Match(chain.Frames[f], chain.Landmarks[f], blended, outputLandmarks, 0.5)));
            Assert.Equal(blended.Data, LipColor.Match(chain.Frames[f], chain.Landmarks[f], blended, outputLandmarks, 0).Data); // strength 0: the uncorrected frame
        }
        var n = chain.Kept.Length;
        output.WriteLine($"input's own frame-to-frame variation of the lip ring's mean Lab (50 frames): L {vl:F2}, a {va:F2}, b {vb:F2}");
        output.WriteLine($"|mean Lab of the output's lip ring - the input's|, mean over {n} frames:");
        output.WriteLine($"  uncorrected (strength 0):  L {raw[0] / n:F2}, a {raw[1] / n:F2}, b {raw[2] / n:F2}");
        output.WriteLine($"  strength 0.5:              L {half[0] / n:F2}, a {half[1] / n:F2}, b {half[2] / n:F2}");
        output.WriteLine($"  strength 1 (default):      L {matched[0] / n:F2}, a {matched[1] / n:F2}, b {matched[2] / n:F2}");

        var root = new DirectoryInfo(AppContext.BaseDirectory);
        while (root is not null && !File.Exists(Path.Combine(root.FullName, "MuseTalk.Net.sln"))) root = root.Parent;
        var path = Path.Combine(root?.FullName ?? Path.GetTempPath(), "out", "lipcolor-strip.png");
        PngWriter.Write(path, EndToEndTests.Stack(strips));
        output.WriteLine($"strip, left to right: input | blended, uncorrected | blended, lips matched: {path}");

        Assert.True(matched[0] / n <= vl && matched[1] / n <= va && matched[2] / n <= vb, "the matched lips are further from the input's than the input moves by itself");
        Assert.True(matched[0] <= raw[0] && matched[1] <= raw[1] && matched[2] <= raw[2], "matching must not move the lips away from the input's colour");
    }
}
