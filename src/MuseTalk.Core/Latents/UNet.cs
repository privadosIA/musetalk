using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace MuseTalk.Core.Latents;

/// <summary>
/// MuseTalk's UNet (ONNX), one forward pass per frame at timestep 0: the 8-channel latent input of <see cref="VaeEncoder"/> and the audio window of the frame
/// (50 x 384, <c>WhisperWindows</c>) to the 4-channel latent of the new face. The constant positional encoding the original applies to the audio and the
/// timestep are inside the ONNX file (<c>tools/export_onnx.py</c>). fp32 or fp16 is the file's: inputs and outputs are float32 in both.
/// </summary>
public sealed class UNet : IDisposable
{
    public const int AudioTokens = 50;
    public const int AudioChannels = 384;
    public const int AudioLength = AudioTokens * AudioChannels;
    public const int OutputLength = VaeEncoder.LatentChannels * VaeEncoder.LatentSize * VaeEncoder.LatentSize;
    /// <summary>Frames per run, as <c>--batch_size</c> of the original's <c>inference.py</c>.</summary>
    public const int DefaultBatchSize = 8;

    private readonly InferenceSession _session;

    public UNet(string modelPath, SessionOptions? options = null)
    {
        _session = options is null ? new InferenceSession(modelPath) : new InferenceSession(modelPath, options);
        foreach (var name in new[] { "latents", "audio" })
            if (!_session.InputNames.Contains(name)) throw new InvalidDataException($"{modelPath}: no input '{name}' (this is not the UNet of tools/export_onnx.py)");
    }

    /// <summary>
    /// <paramref name="latents"/> is [n, 8, 32, 32] and <paramref name="audio"/> [n, 50, 384], both flattened; the result is [n, 4, 32, 32].
    /// Frames go through in batches of <paramref name="batchSize"/> (the last one may be smaller).
    /// </summary>
    public float[] Predict(float[] latents, float[] audio, int batchSize = DefaultBatchSize)
    {
        if (batchSize < 1) throw new ArgumentOutOfRangeException(nameof(batchSize));
        if (latents.Length == 0 || latents.Length % VaeEncoder.UNetInputLength != 0) throw new ArgumentException($"{latents.Length} values are not a whole number of 8x32x32 inputs", nameof(latents));
        var frames = latents.Length / VaeEncoder.UNetInputLength;
        if (audio.Length != frames * AudioLength) throw new ArgumentException($"{frames} frames need {frames * AudioLength} audio values, not {audio.Length}", nameof(audio));

        var result = new float[frames * OutputLength];
        for (var start = 0; start < frames; start += batchSize)
        {
            var n = Math.Min(batchSize, frames - start);
            var latentTensor = new DenseTensor<float>(latents.AsMemory(start * VaeEncoder.UNetInputLength, n * VaeEncoder.UNetInputLength),
                [n, 2 * VaeEncoder.LatentChannels, VaeEncoder.LatentSize, VaeEncoder.LatentSize]);
            var audioTensor = new DenseTensor<float>(audio.AsMemory(start * AudioLength, n * AudioLength), [n, AudioTokens, AudioChannels]);
            using var run = _session.Run([NamedOnnxValue.CreateFromTensor("latents", latentTensor), NamedOnnxValue.CreateFromTensor("audio", audioTensor)]);
            run[0].AsTensor<float>().ToArray().CopyTo(result, start * OutputLength);
        }
        return result;
    }

    public void Dispose() => _session.Dispose();
}
