using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace MuseTalk.Core.Audio;

/// <summary>
/// The whisper-tiny encoder (ONNX, exported by tools/export_onnx.py): log-mel (1, 80, 3000) to the five hidden states stacked (1, 1500, 5, 384).
/// Audio is cut in 30 s segments as the original does; the result is trimmed to <c>floor(seconds * 50)</c> frames.
/// </summary>
public sealed class WhisperEncoder : IDisposable
{
    public const int SegmentFrames = 1500;

    private readonly InferenceSession _session;
    private readonly string _input;

    public WhisperEncoder(string modelPath, SessionOptions? options = null)
    {
        _session = options is null ? new InferenceSession(modelPath) : new InferenceSession(modelPath, options);
        _input = _session.InputNames[0];
    }

    /// <summary>[1500, 5, 384] flattened for one padded 30 s segment.</summary>
    public float[] EncodeSegment(float[] logMel)
    {
        var input = new DenseTensor<float>(logMel, [1, WhisperLogMel.NMels, WhisperLogMel.NFrames]);
        using var results = _session.Run([NamedOnnxValue.CreateFromTensor(_input, input)]);
        return results[0].AsTensor<float>().ToArray();
    }

    /// <summary>The hidden states of 16 kHz mono audio: [frames, 5, 384] flattened, frames = floor(seconds * 50).</summary>
    public float[] Extract(ReadOnlySpan<float> audio16k)
    {
        if (audio16k.Length == 0) throw new ArgumentException("no audio", nameof(audio16k));
        var segment = WhisperLogMel.NSamples;
        var count = (audio16k.Length + segment - 1) / segment;
        var all = new float[count * SegmentFrames * WhisperWindows.FrameStride];
        for (var s = 0; s < count; s++)
        {
            var part = audio16k.Slice(s * segment, Math.Min(segment, audio16k.Length - s * segment));
            EncodeSegment(WhisperLogMel.Compute(part)).CopyTo(all, s * SegmentFrames * WhisperWindows.FrameStride);
        }
        var frames = (int)Math.Floor(audio16k.Length / (double)WhisperLogMel.SampleRate * WhisperWindows.AudioFps);
        return all.AsSpan(0, frames * WhisperWindows.FrameStride).ToArray();
    }

    public void Dispose() => _session.Dispose();
}
