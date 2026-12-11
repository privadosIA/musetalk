using MuseTalk.Core.Face;
using MuseTalk.Core.Pipeline;
using MuseTalk.Core.Video;

namespace MuseTalk.Tests.Face;

/// <summary>Following the last good face when a frame gives none (blazeface-full-range, D3), with a scripted detector and landmarker.</summary>
public class FaceTrackerHoldTests
{
    /// <summary>What each frame offers: whether the landmarker still sees the face from the previous region, and whether the detector finds one.</summary>
    private sealed class Script : IFaceDetector, IFaceLandmarker
    {
        private readonly Func<int, (bool Tracked, bool Detected)> _frames;
        private bool _fromDetection;
        public int Frame;
        public Script(Func<int, (bool Tracked, bool Detected)> frames) => _frames = frames;

        public IReadOnlyList<FaceDetection> Detect(RgbFrame image)
        {
            if (!_frames(Frame).Detected) return [];
            _fromDetection = true;
            return [new FaceDetection(10, 10, 110, 110, [(40, 50), (80, 50), (60, 70), (60, 90), (20, 60), (100, 60)], 0.9)];
        }

        public FaceLandmarks Run(RgbFrame image, RotatedRect roi)
        {
            var ok = _fromDetection ? _frames(Frame).Detected : _frames(Frame).Tracked;
            _fromDetection = false;
            // the landmarks of frame n are shifted by n pixels, so that the test can tell whose landmarks it got back
            var x = Enumerable.Range(0, FaceLandmarks.Count).Select(i => (float)(100 + i % 20 + Frame)).ToArray();
            var y = Enumerable.Range(0, FaceLandmarks.Count).Select(i => (float)(100 + i / 20)).ToArray();
            return new FaceLandmarks(x, y, new float[FaceLandmarks.Count], ok ? 0.99 : 0.01, roi);
        }

        public void Dispose() { }
    }

    private static readonly RgbFrame Blank = new(new byte[12], 2, 2);

    /// <summary>Runs <paramref name="frames"/> frames and gives, per frame, the landmarks' x of the first point (null: no face) and whether they were followed.</summary>
    private static List<(float? X, bool Followed)> Run(int frames, int hold, Func<int, (bool Tracked, bool Detected)> script, out FaceTracker tracker)
    {
        var s = new Script(script);
        tracker = new FaceTracker(s, s, hold);
        var results = new List<(float?, bool)>();
        for (var f = 0; f < frames; f++)
        {
            s.Frame = f;
            var l = tracker.Process(Blank);
            results.Add((l?.X[0], l?.Followed ?? false));
        }
        return results;
    }


    [Fact]
    public void A_short_loss_follows_the_previous_face_and_the_face_found_again_is_not_followed()
    {
        // frame 0 finds the face by detection; frames 1-3 neither track nor detect it; frame 4 detects it again
        var r = Run(6, 12, f => f switch { 0 => (false, true), >= 1 and <= 3 => (false, false), 4 => (false, true), _ => (true, true) }, out var tracker);

        Assert.All(r.Take(1), x => Assert.False(x.Followed));
        Assert.All(r.Skip(1).Take(3), x => { Assert.True(x.Followed); Assert.Equal(100f, x.X); });   // frame 0's landmarks, x of point 0 = 100 + 0 + 0
        Assert.False(r[4].Followed);
        Assert.Equal(104f, r[4].X);                                                                   // the new face of frame 4
        Assert.False(r[5].Followed);
        Assert.Equal(3, tracker.Followed);
    }

    [Fact]
    public void A_long_loss_follows_for_the_hold_and_then_gives_nothing()
    {
        var r = Run(41, 12, f => f == 0 ? (false, true) : (false, false), out var tracker);   // the face is found on frame 0 and never again

        Assert.Equal(12, r.Count(x => x.Followed));
        Assert.Equal(28, r.Count(x => x.X is null));
        Assert.True(r.Skip(1).Take(12).All(x => x.Followed));                  // the first 12 frames after it
        Assert.True(r.Skip(13).All(x => x.X is null));                          // then nothing: the frames pass as they come
        Assert.Equal(12, tracker.Followed);
    }

    [Fact]
    public void A_hold_of_zero_follows_nothing()
    {
        var r = Run(10, 0, f => f == 0 ? (false, true) : (false, false), out var tracker);

        Assert.Equal(0, r.Count(x => x.Followed));
        Assert.Equal(9, r.Count(x => x.X is null));
        Assert.Equal(0, tracker.Followed);
    }

    [Fact]
    public void With_no_face_anywhere_nothing_is_followed_or_returned()
    {
        var r = Run(20, 12, _ => (false, false), out var tracker);

        Assert.All(r, x => { Assert.Null(x.X); Assert.False(x.Followed); });
        Assert.Equal(0, tracker.Followed);
    }

    [Fact]
    public void A_face_found_again_gives_the_hold_back_in_full()
    {
        // 8 frames lost, a face, 8 lost again: with a hold of 12 every lost frame is followed because the count started over
        var r = Run(18, 12, f => f == 0 || f == 9 ? (false, true) : (false, false), out var tracker);

        Assert.Equal(16, r.Count(x => x.Followed));
        Assert.Equal(16, tracker.Followed);
        Assert.Equal(109f, r[9].X);                       // the face of frame 9 is the one followed afterwards
        Assert.Equal(109f, r[10].X);
    }

    [Fact]
    public void The_landmarker_can_take_the_face_back_from_the_last_region_without_the_detector()
    {
        // frames 1-2 lose the face; at frame 3 the landmarker sees it again from the region of the last good face (the detector still finds nothing)
        var r = Run(5, 12, f => f switch { 0 => (false, true), 1 or 2 => (false, false), _ => (true, false) }, out var tracker);

        Assert.True(r[1].Followed && r[2].Followed);
        Assert.False(r[3].Followed);
        Assert.Equal(103f, r[3].X);
        Assert.False(r[4].Followed);
        Assert.Equal(2, tracker.Followed);
    }
}

/// <summary>The line the log gives for each run of frames with no face.</summary>
public class NoFaceRunsTests
{
    private static FaceLandmarks Face(bool followed = false) => new(new float[FaceLandmarks.Count], new float[FaceLandmarks.Count], new float[FaceLandmarks.Count], 1, new RotatedRect(0, 0, 1, 1, 0)) { Followed = followed };

    private static (List<string> Lines, int Followed) Feed(params string[] frames)   // f = found, F = followed, . = nothing
    {
        var lines = new List<string>();
        var runs = new NoFaceRuns(lines.Add);
        for (var i = 0; i < frames.Length; i++) runs.Add(i, frames[i] switch { "f" => Face(), "F" => Face(true), _ => null });
        runs.Close(frames.Length - 1);
        return (lines, runs.Followed);
    }

    [Fact]
    public void A_short_loss_is_said_once_for_all_its_frames()
    {
        var (lines, followed) = Feed("f", "f", "F", "F", "F", "f");   // frames 3-5 (1-based) followed frame 2's face
        Assert.Equal(["frames 3-5: no face found, following the face of frame 2 (3 frames)"], lines);
        Assert.Equal(3, followed);
    }

    [Fact]
    public void A_long_loss_says_how_many_followed_and_how_many_passed()
    {
        var (lines, followed) = Feed(["f", .. Enumerable.Repeat("F", 12), .. Enumerable.Repeat(".", 28), "f"]);
        Assert.Equal(["frames 2-41: no face found; the first 12 followed the face of frame 1, the other 28 were written as they came"], lines);
        Assert.Equal(12, followed);
    }

    [Fact]
    public void Frames_that_only_pass_and_runs_of_one_frame_are_said_plainly()
    {
        var (lines, followed) = Feed(".", ".", "f", "F", "f", ".");
        Assert.Equal(["frames 1-2: no face found, written as they came (2 frames)",
                      "frame 4: no face found, following the face of frame 3 (1 frame)",
                      "frame 6: no face found, written as they came (1 frame)"], lines);
        Assert.Equal(1, followed);
    }

    [Fact]
    public void A_clip_with_every_frame_found_says_nothing()
    {
        Assert.Empty(Feed("f", "f", "f").Lines);
    }
}
