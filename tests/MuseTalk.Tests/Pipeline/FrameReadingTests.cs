using MuseTalk.Core.Video;
using MuseTalk.Tests.Support;

namespace MuseTalk.Tests.Pipeline;

/// <summary>Reading a clip gives exactly its frames, not the ones the container's timestamps would invent.</summary>
public class FrameReadingTests
{
    // The study's clip (Wan) has its video starting at 0.0333 s and a longer audio track: ffmpeg's default frame-rate conversion filled the gap
    // by repeating the first frame, so the output had one more frame than the input and every frame came one place late.
    [Fact]
    public void A_clip_whose_video_starts_late_is_read_frame_for_frame()
    {
        using var folder = new TempFolder();
        var clip = System.IO.Path.Combine(folder.Path, "late.mp4");
        // 30 frames of a counter; the video is delayed by one frame (-itsoffset) and the audio is longer than the video.
        Ffmpeg.Make("-f", "lavfi", "-i", "sine=frequency=440:duration=1.2", "-itsoffset", "0.0333333", "-f", "lavfi", "-i", "testsrc=size=64x64:rate=30:duration=1",
                    "-map", "1:v", "-map", "0:a", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", clip);
        var info = FfmpegVideo.Probe(clip);
        var counted = FfmpegVideo.CountFrames(clip);

        var frames = FfmpegVideo.ReadFrames(clip, info).ToList();

        Assert.Equal(30, counted);
        Assert.Equal(counted, frames.Count);
        Assert.False(frames[0].Data.AsSpan().SequenceEqual(frames[1].Data), "the first frame was repeated");
    }
}
