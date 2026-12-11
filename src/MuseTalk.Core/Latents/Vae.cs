using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using MuseTalk.Core.Video;

namespace MuseTalk.Core.Latents;

/// <summary>
/// The VAE encoder of MuseTalk (<c>sd-vae-ft-mse</c>, ONNX): a 256x256 face crop to the 8-channel 32x32 input of the UNet, masked latent first and
/// reference latent second, as <c>VAE.get_latents_for_unet</c> builds it, but with the **mean** of the latent distribution where the original draws a
/// random sample (design D1.4): deterministic. The ONNX model already multiplies by the VAE's scaling factor.
/// </summary>
public sealed class VaeEncoder : IDisposable
{
    public const int ImageSize = 256;
    public const int LatentSize = 32;
    public const int LatentChannels = 4;
    /// <summary>Floats of one UNet input: 8 channels of 32x32.</summary>
    public const int UNetInputLength = 2 * LatentChannels * LatentSize * LatentSize;

    private readonly InferenceSession _session;
    private readonly string _input;

    public VaeEncoder(string modelPath, SessionOptions? options = null)
    {
        _session = options is null ? new InferenceSession(modelPath) : new InferenceSession(modelPath, options);
        _input = _session.InputNames[0];
    }

    /// <summary>
    /// <c>VAE.preprocess_img</c>: RGB bytes to planar floats in [-1, 1]; with <paramref name="lowerHalfBlack"/> the lower half is zeroed before the
    /// normalisation, so it ends up at -1 (the original multiplies by a mask that keeps the top 128 rows).
    /// </summary>
    public static float[] Preprocess(RgbFrame crop, bool lowerHalfBlack)
    {
        if (crop.Width != ImageSize || crop.Height != ImageSize) throw new ArgumentException($"the VAE takes {ImageSize}x{ImageSize} crops, not {crop.Width}x{crop.Height}", nameof(crop));
        var plane = ImageSize * ImageSize;
        var result = new float[3 * plane];
        for (var y = 0; y < ImageSize; y++)
            for (var x = 0; x < ImageSize; x++)
                for (var c = 0; c < 3; c++)
                {
                    var value = lowerHalfBlack && y >= ImageSize / 2 ? 0f : crop.Data[(y * ImageSize + x) * 3 + c] / 255f;
                    result[c * plane + y * ImageSize + x] = (value - 0.5f) / 0.5f;
                }
        return result;
    }

    /// <summary>The UNet input of each crop: [crops, 8, 32, 32] flattened (masked latent in channels 0-3, reference latent in 4-7).</summary>
    public float[] Encode(IReadOnlyList<RgbFrame> crops)
    {
        var plane = 3 * ImageSize * ImageSize;
        var batch = new float[2 * crops.Count * plane];
        for (var i = 0; i < crops.Count; i++)
        {
            Preprocess(crops[i], true).CopyTo(batch, 2 * i * plane);
            Preprocess(crops[i], false).CopyTo(batch, (2 * i + 1) * plane);
        }
        using var results = _session.Run([NamedOnnxValue.CreateFromTensor(_input, new DenseTensor<float>(batch, [2 * crops.Count, 3, ImageSize, ImageSize]))]);
        var mean = results.First(r => r.Name == "latent_mean").AsTensor<float>().ToArray(); // (2n, 4, 32, 32): masked, reference, masked, reference, ...
        return mean; // the pairs are already adjacent: crop i is rows 2i (masked) and 2i + 1 (reference), which is channel order masked then reference
    }

    public void Dispose() => _session.Dispose();
}

/// <summary>The VAE decoder: scaled latents (4x32x32) to 256x256 RGB images, as <c>VAE.decode_latents</c> (minus its reversal to BGR, which only OpenCV needs).</summary>
public sealed class VaeDecoder : IDisposable
{
    private readonly InferenceSession _session;
    private readonly string _input;

    public VaeDecoder(string modelPath, SessionOptions? options = null)
    {
        _session = options is null ? new InferenceSession(modelPath) : new InferenceSession(modelPath, options);
        _input = _session.InputNames[0];
    }

    /// <summary><paramref name="latents"/> is [n, 4, 32, 32] flattened; the images come back in the same order.</summary>
    public RgbFrame[] Decode(float[] latents)
    {
        var each = VaeEncoder.LatentChannels * VaeEncoder.LatentSize * VaeEncoder.LatentSize;
        if (latents.Length == 0 || latents.Length % each != 0) throw new ArgumentException($"{latents.Length} values are not a whole number of 4x32x32 latents", nameof(latents));
        var n = latents.Length / each;
        using var results = _session.Run([NamedOnnxValue.CreateFromTensor(_input, new DenseTensor<float>(latents, [n, VaeEncoder.LatentChannels, VaeEncoder.LatentSize, VaeEncoder.LatentSize]))]);
        var image = results[0].AsTensor<float>().ToArray(); // (n, 3, 256, 256) about [-1, 1]

        const int size = VaeEncoder.ImageSize;
        var plane = size * size;
        var frames = new RgbFrame[n];
        for (var i = 0; i < n; i++)
        {
            var data = new byte[3 * plane];
            for (var c = 0; c < 3; c++)
                for (var p = 0; p < plane; p++)
                {
                    var v = Math.Clamp(image[(i * 3 + c) * plane + p] / 2 + 0.5f, 0f, 1f);
                    data[p * 3 + c] = (byte)Math.Round(v * 255, MidpointRounding.ToEven);
                }
            frames[i] = new RgbFrame(data, size, size);
        }
        return frames;
    }

    public void Dispose() => _session.Dispose();
}
