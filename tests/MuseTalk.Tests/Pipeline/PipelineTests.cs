using MuseTalk.Cli;
using MuseTalk.Core.Pipeline;
using MuseTalk.Core.Video;
using MuseTalk.Tests.Support;
using Xunit.Abstractions;

namespace MuseTalk.Tests.Pipeline;

/// <summary>Whole runs, through the command line and the pipeline, on the fixture clip (a CPU run takes about 1.6 s per frame).</summary>
public class PipelineTests(ITestOutputHelper output)
{
    private static string Clip => Fixtures.Path("clip.mp4");
    private static string Voice => Fixtures.Path("voice.wav");

    /// <summary>The lower half of the face box of the fixture clip (it does not move): where the mouth and the chin are.</summary>
    private static (int X1, int Y1, int X2, int Y2) LowerFace()
    {
        var row = NpyReader.Read(Fixtures.Path("cpu-fp32/blend_boxes.npy")).Data.AsSpan(0, 12).ToArray();   // x1, y1, x2, y2 of the face box are columns 4 to 7
        return ((int)row[4], ((int)row[5] + (int)row[7]) / 2, (int)row[6], (int)row[7]);
    }

    /// <summary>Mean squared difference over a region of two frames, as PSNR.</summary>
    private static double RegionPsnr(RgbFrame a, RgbFrame b, int x1, int y1, int x2, int y2)
    {
        double sum = 0;
        long n = 0;
        for (var y = y1; y < y2; y++)
            for (var x = x1; x < x2; x++)
                for (var c = 0; c < 3; c++)
                {
                    double d = a.Data[(y * a.Width + x) * 3 + c] - b.Data[(y * b.Width + x) * 3 + c];
                    sum += d * d;
                    n++;
                }
        var mse = sum / n;
        return mse == 0 ? 99 : 10 * Math.Log10(255.0 * 255 / mse);
    }

    [RequiresFixtures("clip.mp4", "voice.wav", "cpu-fp32/blend_boxes.npy", Models = [ReplacementChain.Detector, ReplacementChain.Landmarker, ReplacementChain.Whisper, ReplacementChain.VaeEnc, ReplacementChain.VaeDec, ReplacementChain.Unet])]
    public void A_five_second_clip_comes_out_with_the_same_frames_rate_size_and_duration_and_no_audio()
    {
        using var temp = new TempFolder();
        var video = temp.File("five.mp4");
        var audio = temp.File("five.wav");
        Ffmpeg.Make("-stream_loop", "2", "-i", Clip, "-t", "5", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-an", video);
        Ffmpeg.Make("-stream_loop", "2", "-i", Voice, "-t", "5", audio);
        var before = Ffmpeg.Describe(video);
        Assert.Equal(125, before.Frames);

        var result = Commands.Run(["lipsync", "--video", video, "--audio", audio, "--out", temp.File("synced.mp4"), "--models", ModelPaths.Folder, "--quiet"], TextWriter.Null, TextWriter.Null);
        Assert.Equal(0, result);

        var after = Ffmpeg.Describe(temp.File("synced.mp4"));
        output.WriteLine($"input  {before.Frames} frames, {before.Duration:0.000} s, {before.Fps} fps, {before.Width}x{before.Height}, {before.Codec} {before.PixelFormat}");
        output.WriteLine($"output {after.Frames} frames, {after.Duration:0.000} s, {after.Fps} fps, {after.Width}x{after.Height}, {after.Codec} {after.PixelFormat}, {after.AudioStreams} audio streams");
        Assert.Equal(before.Frames, after.Frames);
        Assert.Equal(before.Duration, after.Duration, 3);
        Assert.Equal(before.Fps, after.Fps, 6);
        Assert.Equal((before.Width, before.Height), (after.Width, after.Height));
        Assert.Equal(("h264", "yuv420p", 0), (after.Codec, after.PixelFormat, after.AudioStreams));
        Assert.False(File.Exists(temp.File("synced.mp4.part")), "the partial file must be gone");

        // it did change the mouth, and only the face: the top of the frame is the input's (to what H.264 leaves)
        var original = FfmpegVideo.ReadFrames(video, FfmpegVideo.Probe(video)).Skip(30).First();
        var synced = FfmpegVideo.ReadFrames(temp.File("synced.mp4"), FfmpegVideo.Probe(temp.File("synced.mp4"))).Skip(30).First();
        var corner = RegionPsnr(original, synced, 0, 0, 300, 200);
        var (x1, y1, x2, y2) = LowerFace();
        var mouth = RegionPsnr(original, synced, x1, y1, x2, y2);
        output.WriteLine($"frame 30 against the input: top-left corner {corner:0.0} dB, lower half of the face {mouth:0.0} dB");
        Assert.True(corner > 35, $"the corner moved ({corner:0.0} dB)");
        Assert.True(mouth < corner - 8, $"the lower face is as the input's ({mouth:0.0} dB, the corner {corner:0.0} dB): nothing was re-synced");
    }

    [RequiresFixtures("clip.mp4", "voice.wav", "cpu-fp32/blend_boxes.npy", Models = [ReplacementChain.Detector, ReplacementChain.Landmarker, ReplacementChain.Whisper, ReplacementChain.VaeEnc, ReplacementChain.VaeDec, ReplacementChain.Unet])]
    public void The_output_has_the_videos_frames_whatever_the_length_of_the_audio()
    {
        using var temp = new TempFolder();
        var video = temp.File("ten.mp4");
        Ffmpeg.Make("-i", Clip, "-frames:v", "10", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-an", video);
        Ffmpeg.Make("-i", Voice, "-t", "0.2", temp.File("short.wav"));   // ends halfway through the video
        Ffmpeg.Make("-i", Voice, "-t", "2", temp.File("long.wav"));      // goes on for another 1.6 s

        var models = ModelSet.Open(ModelPaths.Folder);
        using var pipeline = new LipSyncPipeline(models);
        foreach (var name in new[] { "short", "long" })
        {
            var log = new List<string>();
            var result = pipeline.Run(new LipSyncOptions(video, temp.File($"{name}.wav"), temp.File($"{name}-out.mp4")), log.Add);
            var after = Ffmpeg.Describe(temp.File($"{name}-out.mp4"));
            output.WriteLine($"{name} audio: {after.Frames} frames, {after.Duration:0.000} s; {string.Join(" | ", log.Where(l => l.Contains("audio")))}");
            Assert.Equal(10, result.Frames);
            Assert.Equal(10, after.Frames);
            Assert.Equal(0.4, after.Duration, 3);
            Assert.Equal(0, result.PassedThrough);
            Assert.Contains(log, l => l.Contains(name == "short" ? "the end of the video is silent" : "the end of the audio is dropped"));
        }
    }

    [RequiresFixtures("clip.mp4", "voice.wav", "cpu-fp32/blend_boxes.npy", Models = [ReplacementChain.Detector, ReplacementChain.Landmarker, ReplacementChain.Whisper, ReplacementChain.VaeEnc, ReplacementChain.VaeDec, ReplacementChain.Unet])]
    public void Frames_with_no_face_follow_the_last_face_or_come_as_they_came_and_a_clip_with_no_face_is_an_error_that_leaves_no_file()
    {
        using var temp = new TempFolder();
        Ffmpeg.Make("-i", Clip, "-frames:v", "5", "-c:v", "libx264", "-pix_fmt", "yuv420p", temp.File("face.mp4"));
        Ffmpeg.Make("-f", "lavfi", "-i", "color=c=0x606060:s=896x896:r=25", "-frames:v", "5", "-c:v", "libx264", "-pix_fmt", "yuv420p", temp.File("gray.mp4"));
        Ffmpeg.Make("-i", temp.File("face.mp4"), "-i", temp.File("gray.mp4"), "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0", "-c:v", "libx264", "-pix_fmt", "yuv420p", temp.File("mixed.mp4"));
        Ffmpeg.Make("-i", Voice, "-t", "0.4", temp.File("audio.wav"));

        using var pipeline = new LipSyncPipeline(ModelSet.Open(ModelPaths.Folder));
        // with the hold turned off, as port-musetalk had it: the frames with no face come out as they came
        var result = pipeline.Run(new LipSyncOptions(temp.File("mixed.mp4"), temp.File("audio.wav"), temp.File("mixed-out.mp4"), FaceHold: 0));
        Assert.Equal(10, result.Frames);
        Assert.Equal((5, 0), (result.PassedThrough, result.Followed));
        var input = FfmpegVideo.ReadFrames(temp.File("mixed.mp4"), FfmpegVideo.Probe(temp.File("mixed.mp4"))).ToList();
        var synced = FfmpegVideo.ReadFrames(temp.File("mixed-out.mp4"), FfmpegVideo.Probe(temp.File("mixed-out.mp4"))).ToList();
        for (var i = 5; i < 10; i++) Assert.True(RegionPsnr(input[i], synced[i], 0, 0, 896, 896) > 40, $"frame {i} had no face and must be as it came");

        // with the default hold (12) the five gray frames follow the last face: their mouth is drawn where the face was, and the log says so once
        var log = new List<string>();
        var followed = pipeline.Run(new LipSyncOptions(temp.File("mixed.mp4"), temp.File("audio.wav"), temp.File("followed-out.mp4")), log.Add);
        Assert.Equal(10, followed.Frames);
        Assert.Equal((0, 5), (followed.PassedThrough, followed.Followed));
        Assert.Contains(log, l => l.StartsWith("face detector: full range") && l.Contains("up to 12 frames"));
        Assert.Contains("frames 6-10: no face found, following the face of frame 5 (5 frames)", log);
        Assert.Contains(log, l => l.StartsWith("5 of 10 frames had no face and followed"));
        var grown = FfmpegVideo.ReadFrames(temp.File("followed-out.mp4"), FfmpegVideo.Probe(temp.File("followed-out.mp4"))).ToList();
        var (x1, y1, x2, y2) = LowerFace();
        Assert.True(RegionPsnr(input[7], grown[7], x1, y1, x2, y2) < 40, "a followed frame must have its lower face drawn");

        var error = Assert.Throws<InvalidDataException>(() => pipeline.Run(new LipSyncOptions(temp.File("gray.mp4"), temp.File("audio.wav"), temp.File("none-out.mp4"))));
        Assert.Contains("gray.mp4", error.Message);
        Assert.Contains("no face", error.Message);
        Assert.Empty(Directory.GetFiles(temp.Path, "none-out*"));
    }

    [RequiresFixtures("clip.mp4", "voice.wav", "cpu-fp32/blend_boxes.npy", Models = [ReplacementChain.Detector, ReplacementChain.Landmarker, ReplacementChain.Whisper, ReplacementChain.VaeEnc, ReplacementChain.VaeDec, ReplacementChain.Unet])]
    public void Strength_zero_gives_the_uncorrected_frames_through_the_whole_run()
    {
        using var temp = new TempFolder();
        Ffmpeg.Make("-i", Clip, "-frames:v", "8", "-c:v", "libx264", "-pix_fmt", "yuv420p", temp.File("eight.mp4"));
        Ffmpeg.Make("-i", Voice, "-t", "0.32", temp.File("audio.wav"));
        using var pipeline = new LipSyncPipeline(ModelSet.Open(ModelPaths.Folder));
        pipeline.Run(new LipSyncOptions(temp.File("eight.mp4"), temp.File("audio.wav"), temp.File("matched.mp4"), ColorStrength: 1));
        pipeline.Run(new LipSyncOptions(temp.File("eight.mp4"), temp.File("audio.wav"), temp.File("plain.mp4"), ColorStrength: 0));
        var matched = FfmpegVideo.ReadFrames(temp.File("matched.mp4"), FfmpegVideo.Probe(temp.File("matched.mp4"))).Last();
        var plain = FfmpegVideo.ReadFrames(temp.File("plain.mp4"), FfmpegVideo.Probe(temp.File("plain.mp4"))).Last();
        var (x1, y1, x2, y2) = LowerFace();
        var lips = RegionPsnr(matched, plain, x1, y1, x2, y2);
        output.WriteLine($"last frame, lips matched against not: {lips:0.0} dB in the lower half of the face");
        Assert.True(lips < 45, "the colour match changed nothing");
        Assert.True(RegionPsnr(matched, plain, 0, 0, 300, 200) > 45, "the colour match must leave the rest alone");
    }
}
