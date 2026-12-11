using MuseTalk.Core.Latents;
using MuseTalk.Core.Video;
using MuseTalk.Tests.Support;
using Xunit.Abstractions;

namespace MuseTalk.Tests.Latents;

public class VaeTests(ITestOutputHelper output)
{
    private const string Encoder = "vae_encoder.fp32.onnx";
    private const string Decoder = "vae_decoder.fp32.onnx";

    // ---------------------------------------------------------------- without models
    [Fact]
    public void Preprocessing_maps_bytes_to_minus_one_one_planar_and_blacks_out_the_lower_half()
    {
        var data = new byte[256 * 256 * 3];
        for (var i = 0; i < data.Length; i += 3) { data[i] = 255; data[i + 1] = 0; data[i + 2] = 51; }
        var frame = new RgbFrame(data, 256, 256);

        var full = VaeEncoder.Preprocess(frame, false);
        var plane = 256 * 256;
        Assert.Equal(1f, full[0]);                 // R = 255
        Assert.Equal(-1f, full[plane]);            // G = 0
        Assert.Equal((51 / 255f - 0.5f) / 0.5f, full[2 * plane], 6f);

        var masked = VaeEncoder.Preprocess(frame, true);
        Assert.Equal(1f, masked[127 * 256]);       // row 127 is the last of the top half
        Assert.Equal(-1f, masked[128 * 256]);      // row 128 on: black (0 before the normalisation) in every channel
        Assert.Equal(-1f, masked[128 * 256 + plane * 2 + 5]);
        Assert.Equal(-1f, masked[plane - 1]);
    }

    [Fact]
    public void A_crop_of_another_size_is_refused() =>
        Assert.Throws<ArgumentException>(() => VaeEncoder.Preprocess(new RgbFrame(new byte[100 * 100 * 3], 100, 100), false));

    // ---------------------------------------------------------------- with the models and the fixtures
    [RequiresFixtures("cpu-fp32/frame_indices.npy", "cpu-fp32/latents_masked_mean.npy", "cpu-fp32/latents_ref_mean.npy", Models = [Encoder])]
    public void Latents_of_the_originals_crops_match_the_originals_means()
    {
        var kept = NpyReader.Read(Fixtures.Path("cpu-fp32/frame_indices.npy")).Data.Select(v => (int)v).ToArray();
        var masked = NpyReader.Read(Fixtures.Path("cpu-fp32/latents_masked_mean.npy")); // (kept, 4, 32, 32)
        var reference = NpyReader.Read(Fixtures.Path("cpu-fp32/latents_ref_mean.npy"));
        var crops = kept.Select(f => Images.ReadPng(Fixtures.Path($"cpu-fp32/crops/{f:D8}.png"))).ToList();

        using var encoder = new VaeEncoder(ModelPaths.Path(Encoder));
        var ours = encoder.Encode(crops); // (kept, 8, 32, 32)

        const int each = 4 * 32 * 32;
        double worst = 1;
        for (var k = 0; k < kept.Length; k++)
        {
            var o = k * 2 * each;
            worst = Math.Min(worst, Compare.Cosine(ours.AsSpan(o, each), masked.Data.AsSpan(k * each, each)));
            worst = Math.Min(worst, Compare.Cosine(ours.AsSpan(o + each, each), reference.Data.AsSpan(k * each, each)));
        }
        output.WriteLine($"latent means of {kept.Length} crops (masked and reference) against the original's: worst cos {worst:F8}");
        Assert.True(worst >= 0.999, $"worst cos {worst}");
    }

    [RequiresFixtures("cpu-fp32/frame_indices.npy", "cpu-fp32/latents_masked_mean.npy", "cpu-fp32/latents_masked_std.npy", "cpu-fp32/latents_input_sampled.npy",
                      "cpu-fp32/latents_ref_mean.npy", "cpu-fp32/latents_ref_std.npy")]
    public void The_original_samples_stay_within_their_distribution_which_is_why_the_mean_is_used()
    {
        // the original draws sample = mean + std * noise: how far it is from the mean is what parity on the mean leaves out, so it is reported (design D1.4)
        const int each = 4 * 32 * 32;
        var kept = NpyReader.Read(Fixtures.Path("cpu-fp32/frame_indices.npy")).Data.Length;
        var maskedMean = NpyReader.Read(Fixtures.Path("cpu-fp32/latents_masked_mean.npy")).Data;
        var maskedStd = NpyReader.Read(Fixtures.Path("cpu-fp32/latents_masked_std.npy")).Data;
        var sampled = NpyReader.Read(Fixtures.Path("cpu-fp32/latents_input_sampled.npy")).Data; // (kept, 8, 32, 32): masked first
        double sum = 0;
        var count = 0;
        for (var k = 0; k < kept; k++)
            for (var i = 0; i < each; i++)
            {
                var z = (sampled[k * 2 * each + i] - maskedMean[k * each + i]) / Math.Max(1e-9, maskedStd[k * each + i]);
                sum += z * z; count++;
            }
        var rms = Math.Sqrt(sum / count);
        output.WriteLine($"the original's masked samples are the mean plus {rms:F3} standard deviations (rms); seeded, so the same on every run");
        Assert.InRange(rms, 0.8, 1.2); // a unit-variance noise
    }

    [RequiresFixtures("cpu-fp32/frame_indices.npy", "cpu-fp32/pred_latents.npy", Models = [Decoder])]
    public void Decoding_the_originals_UNet_output_matches_the_originals_images()
    {
        var kept = NpyReader.Read(Fixtures.Path("cpu-fp32/frame_indices.npy")).Data.Select(v => (int)v).ToArray();
        var latents = NpyReader.Read(Fixtures.Path("cpu-fp32/pred_latents.npy")); // (kept, 4, 32, 32)

        using var decoder = new VaeDecoder(ModelPaths.Path(Decoder));
        var images = decoder.Decode(latents.Data);
        Assert.Equal(kept.Length, images.Length);

        var worst = double.MaxValue;
        for (var k = 0; k < kept.Length; k++)
            worst = Math.Min(worst, Images.Psnr(images[k], Images.ReadPng(Fixtures.Path($"cpu-fp32/decoded/{kept[k]:D8}.png"))));
        output.WriteLine($"decoded images of {kept.Length} latents against the original's: worst PSNR {worst:F1} dB");
        Assert.True(worst >= 40, $"worst PSNR {worst:F1} dB");
    }

    [RequiresFixtures("cuda-fp16/frame_indices.npy", "cuda-fp16/latents_masked_mean.npy", "cuda-fp16/latents_ref_mean.npy", Models = ["vae_encoder.fp16.onnx"])]
    public void The_fp16_encoder_matches_the_originals_fp16_run()
    {
        // the fixtures of the CUDA run are not byte-reproducible (CUDA), so the tolerance is the fp16 one of task 3.2
        var kept = NpyReader.Read(Fixtures.Path("cuda-fp16/frame_indices.npy")).Data.Select(v => (int)v).ToArray();
        var masked = NpyReader.Read(Fixtures.Path("cuda-fp16/latents_masked_mean.npy"));
        var reference = NpyReader.Read(Fixtures.Path("cuda-fp16/latents_ref_mean.npy"));
        var crops = kept.Select(f => Images.ReadPng(Fixtures.Path($"cuda-fp16/crops/{f:D8}.png"))).ToList();

        using var encoder = new VaeEncoder(ModelPaths.Path("vae_encoder.fp16.onnx"));
        var ours = encoder.Encode(crops);

        const int each = 4 * 32 * 32;
        double worst = 1;
        for (var k = 0; k < kept.Length; k++)
        {
            worst = Math.Min(worst, Compare.Cosine(ours.AsSpan(k * 2 * each, each), masked.Data.AsSpan(k * each, each)));
            worst = Math.Min(worst, Compare.Cosine(ours.AsSpan(k * 2 * each + each, each), reference.Data.AsSpan(k * each, each)));
        }
        output.WriteLine($"fp16 encoder, latent means of {kept.Length} crops against the original's fp16 run: worst cos {worst:F8}");
        Assert.True(worst >= 0.995, $"worst cos {worst}");
    }

    [RequiresFixtures("cuda-fp16/frame_indices.npy", "cuda-fp16/pred_latents.npy", Models = ["vae_decoder.fp16.onnx"])]
    public void The_fp16_decoder_matches_the_originals_fp16_run()
    {
        var kept = NpyReader.Read(Fixtures.Path("cuda-fp16/frame_indices.npy")).Data.Select(v => (int)v).ToArray();
        var latents = NpyReader.Read(Fixtures.Path("cuda-fp16/pred_latents.npy"));
        using var decoder = new VaeDecoder(ModelPaths.Path("vae_decoder.fp16.onnx"));
        var images = decoder.Decode(latents.Data);
        var worst = double.MaxValue;
        for (var k = 0; k < kept.Length; k++)
            worst = Math.Min(worst, Images.Psnr(images[k], Images.ReadPng(Fixtures.Path($"cuda-fp16/decoded/{kept[k]:D8}.png"))));
        output.WriteLine($"fp16 decoder, {kept.Length} latents against the original's fp16 run: worst PSNR {worst:F1} dB");
        Assert.True(worst >= 40, $"worst PSNR {worst:F1} dB");
    }
}
