namespace MuseTalk.Core.Audio;

/// <summary>
/// MuseTalk's per-frame window of Whisper features (<c>AudioProcessor.get_whisper_chunk</c> of the pinned commit): for each video frame, ten consecutive
/// encoder frames (two before and two after, five hidden states each, 384 values) starting at <c>floor(frame * 50 / fps)</c>, with zero padding at both ends.
/// </summary>
public static class WhisperWindows
{
    public const int AudioFps = 50;          // encoder frames per second
    public const int Layers = 5;             // hidden states
    public const int Dim = 384;
    public const int FrameStride = Layers * Dim;

    /// <summary>
    /// <paramref name="hidden"/> is [frames, 5, 384]; <paramref name="audioSamples"/> the length of the 16 kHz audio it came from.
    /// Returns [videoFrames, 10 * 5, 384] flattened, and the number of video frames, which is <c>floor(seconds * int(fps))</c>.
    /// </summary>
    public static (float[] Windows, int Frames) Build(ReadOnlySpan<float> hidden, int audioSamples, int fps, int paddingLeft = 2, int paddingRight = 2)
    {
        if (fps <= 0) throw new ArgumentOutOfRangeException(nameof(fps));
        var perFrame = 2 * (paddingLeft + paddingRight + 1);
        var multiplier = (double)AudioFps / fps;
        var seconds = audioSamples / (double)WhisperLogMel.SampleRate;
        var numFrames = (int)Math.Floor(seconds * fps);
        var actual = (int)Math.Floor(seconds * AudioFps);
        if (hidden.Length % FrameStride != 0) throw new ArgumentException("hidden must be [frames, 5, 384]", nameof(hidden));
        if (hidden.Length / FrameStride < actual) throw new ArgumentException($"{hidden.Length / FrameStride} encoder frames for {actual} needed", nameof(hidden));

        var paddingNums = (int)Math.Ceiling(multiplier);
        var left = paddingNums * paddingLeft;
        var right = paddingNums * 3 * paddingRight;
        var padded = new float[(left + actual + right) * FrameStride];
        hidden[..(actual * FrameStride)].CopyTo(padded.AsSpan(left * FrameStride));

        var window = perFrame * FrameStride;
        var result = new float[numFrames * window];
        for (var i = 0; i < numFrames; i++)
        {
            var index = (int)Math.Floor(i * multiplier);
            if ((index + perFrame) * FrameStride > padded.Length)
                throw new InvalidOperationException($"frame {i}: window {index}..{index + perFrame} is outside the {padded.Length / FrameStride} padded encoder frames");
            padded.AsSpan(index * FrameStride, window).CopyTo(result.AsSpan(i * window));
        }
        return (result, numFrames);
    }
}
