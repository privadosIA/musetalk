using MuseTalk.Core.Audio;
using MuseTalk.Tests.Support;
using Xunit.Abstractions;

namespace MuseTalk.Tests.Audio;

public class WhisperTests(ITestOutputHelper output)
{
    private const string Encoder = "whisper_tiny_encoder.fp32.onnx";

    /// <summary>hidden[frame] filled with the frame number + 1, so that a window shows which encoder frames it took.</summary>
    private static float[] Numbered(int frames)
    {
        var h = new float[frames * WhisperWindows.FrameStride];
        for (var f = 0; f < frames; f++) Array.Fill(h, f + 1f, f * WhisperWindows.FrameStride, WhisperWindows.FrameStride);
        return h;
    }

    private static float FrameOfWindow(float[] windows, int video, int slot) =>
        windows[(video * 10 + slot) * WhisperWindows.FrameStride];

    [Fact]
    public void Windows_at_25_fps_step_two_encoder_frames_with_zero_padding_around()
    {
        // 2 s of audio: 100 encoder frames, 50 video frames; padding_nums = 2 -> 4 zero frames in front
        var (windows, frames) = WhisperWindows.Build(Numbered(100), 32000, 25);
        Assert.Equal(50, frames);
        Assert.Equal(50 * 10 * WhisperWindows.FrameStride, windows.Length);
        // video frame 0 starts at padded frame 0: four zeros, then encoder frames 1..6 (values 1..6)
        Assert.Equal(new[] { 0f, 0, 0, 0, 1, 2, 3, 4, 5, 6 }, Enumerable.Range(0, 10).Select(s => FrameOfWindow(windows, 0, s)));
        // video frame 10 starts at padded frame 20 = encoder frame 16
        Assert.Equal(17f, FrameOfWindow(windows, 10, 0));
    }

    [Fact]
    public void Windows_at_30_fps_use_a_step_that_is_not_an_integer()
    {
        // multiplier 50/30; padding_nums = 2; video frame 3 starts at floor(3 * 1.666..) = 5 -> encoder frame 5 - 4 = 1 (value 2)
        var (windows, frames) = WhisperWindows.Build(Numbered(100), 32000, 30);
        Assert.Equal(60, frames);
        Assert.Equal(2f, FrameOfWindow(windows, 3, 0));
        Assert.Equal(3f, FrameOfWindow(windows, 4, 0)); // floor(4 * 1.666..) = 6
    }

    [Fact]
    public void The_last_windows_run_into_the_zero_padding()
    {
        var (windows, frames) = WhisperWindows.Build(Numbered(100), 32000, 25);
        Assert.Equal(0f, FrameOfWindow(windows, frames - 1, 9)); // frame 49 starts at 98 = encoder 94..103, the last ones are past the end
        Assert.Equal(95f, FrameOfWindow(windows, frames - 1, 0));
    }

    [Fact]
    public void Too_few_encoder_frames_are_refused() =>
        Assert.Throws<ArgumentException>(() => WhisperWindows.Build(Numbered(10), 32000, 25));

    [RequiresFixtures("cpu-fp32/whisper_hidden.npy", "cpu-fp32/whisper_chunks.npy", "cpu-fp32/frame_indices.npy")]
    public void Windows_equal_the_originals_on_the_originals_hidden_states_at_25_fps()
    {
        var hidden = NpyReader.Read(Fixtures.Path("cpu-fp32/whisper_hidden.npy")); // (1, 110, 5, 384)
        var reference = NpyReader.Read(Fixtures.Path("cpu-fp32/whisper_chunks.npy")); // (kept frames, 50, 384)
        var kept = KeptFrames();
        var (windows, frames) = WhisperWindows.Build(hidden.Data, 32000, 25);
        Assert.Equal(kept[^1] + 1, frames); // the last frame is always kept: the fixture covers the whole clip
        Assert.Equal(reference.Shape[0], kept.Length);
        var ours = Gather(windows, kept);
        Assert.Equal(1.0, Compare.Cosine(ours, reference.Data), 9);
        Assert.Equal(0.0, Compare.MaxAbs(ours, reference.Data), 9);
    }

    [RequiresFixtures("cpu-fp32/whisper_hidden.npy", "cpu-fp32/whisper_chunks_fps30.npz")]
    public void Windows_equal_the_originals_at_30_fps_on_the_fixtures_subset()
    {
        var hidden = NpyReader.Read(Fixtures.Path("cpu-fp32/whisper_hidden.npy"));
        var npz = Fixtures.Path("cpu-fp32/whisper_chunks_fps30.npz");
        var indices = NpyReader.ReadNpz(npz, "frame_indices").Data.Select(v => (int)v).ToArray();
        var reference = NpyReader.ReadNpz(npz, "chunks"); // (subset, 50, 384)
        var (windows, frames) = WhisperWindows.Build(hidden.Data, 32000, 30);
        Assert.Equal(60, frames);

        var size = 50 * 384;
        for (var k = 0; k < indices.Length; k++)
            Assert.Equal(0.0, Compare.MaxAbs(windows.AsSpan(indices[k] * size, size), reference.Data.AsSpan(k * size, size)), 9);
    }

    [RequiresFixtures("cpu-fp32/audio16k.npy", "cpu-fp32/whisper_hidden.npy", Models = [Encoder])]
    public void Encoder_parity_on_the_originals_16k_signal()
    {
        var audio = NpyReader.Read(Fixtures.Path("cpu-fp32/audio16k.npy")).Data;
        var reference = NpyReader.Read(Fixtures.Path("cpu-fp32/whisper_hidden.npy")); // (1, 110, 5, 384)
        using var encoder = new WhisperEncoder(ModelPaths.Path(Encoder));
        var hidden = encoder.Extract(audio); // 100 frames

        var stride = WhisperWindows.FrameStride;
        var worst = 1.0;
        for (var f = 0; f < 100; f++) worst = Math.Min(worst, Compare.Cosine(hidden.AsSpan(f * stride, stride), reference.Data.AsSpan(f * stride, stride)));
        var all = Compare.Cosine(hidden, reference.Data.AsSpan(0, 100 * stride));
        output.WriteLine($"hidden states from the original's 16 kHz signal: cos {all:F8}, worst frame {worst:F8}");
        Assert.True(worst >= 0.999, $"worst frame cos {worst}");
    }

    [RequiresFixtures("voice.wav", "cpu-fp32/whisper_chunks.npy", "cpu-fp32/frame_indices.npy", Models = [Encoder])]
    public void The_whole_chain_from_the_stem_with_our_own_resampler()
    {
        var clip = WavReader.Read(Fixtures.Path("voice.wav"));
        var audio = PolyphaseResampler.Resample(clip.Samples, clip.SampleRate, 16000);
        using var encoder = new WhisperEncoder(ModelPaths.Path(Encoder));
        var hidden = encoder.Extract(audio);
        var (windows, frames) = WhisperWindows.Build(hidden, audio.Length, 25);

        var reference = NpyReader.Read(Fixtures.Path("cpu-fp32/whisper_chunks.npy"));
        var kept = KeptFrames();
        Assert.Equal(kept[^1] + 1, frames);
        var size = 50 * 384;
        var worst = Enumerable.Range(0, kept.Length).Min(k => Compare.Cosine(windows.AsSpan(kept[k] * size, size), reference.Data.AsSpan(k * size, size)));
        var all = Compare.Cosine(Gather(windows, kept), reference.Data);
        output.WriteLine($"windows at 25 fps from the 44.1 kHz stem: cos {all:F6} overall, worst frame {worst:F6}");
        Assert.True(all >= 0.999, $"overall cos {all}");
    }
    /// <summary>The frames the golden run kept (every 5th and always the last); row k of the per-frame fixtures is frame kept[k].</summary>
    private static int[] KeptFrames() => NpyReader.Read(Fixtures.Path("cpu-fp32/frame_indices.npy")).Data.Select(v => (int)v).ToArray();

    private static float[] Gather(float[] windows, int[] kept)
    {
        const int size = 50 * 384;
        var result = new float[kept.Length * size];
        for (var k = 0; k < kept.Length; k++) windows.AsSpan(kept[k] * size, size).CopyTo(result.AsSpan(k * size, size));
        return result;
    }
}
