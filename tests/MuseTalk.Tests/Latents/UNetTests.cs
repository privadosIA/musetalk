using MuseTalk.Core.Latents;
using MuseTalk.Tests.Support;
using Xunit.Abstractions;

namespace MuseTalk.Tests.Latents;

public class UNetTests(ITestOutputHelper output)
{
    [Fact]
    public void The_sizes_follow_the_original()
    {
        Assert.Equal(50 * 384, UNet.AudioLength);
        Assert.Equal(4 * 32 * 32, UNet.OutputLength);
        Assert.Equal(8 * 32 * 32, VaeEncoder.UNetInputLength);
        Assert.Equal(8, UNet.DefaultBatchSize);
    }

    private static (float[] Input, float[] Audio, float[] Expected, int Frames) Fixture(string run)
    {
        var input = NpyReader.Read(Fixtures.Path($"{run}/latents_input_sampled.npy"));  // (kept, 8, 32, 32): the original's own sampled input, seeded
        var expected = NpyReader.Read(Fixtures.Path($"{run}/pred_latents.npy"));         // (kept, 4, 32, 32)
        // the audio windows of the kept frames: the CUDA run is minimal (no audio stage), so both use the fp32 run's windows
        var audio = NpyReader.Read(Fixtures.Path("cpu-fp32/whisper_chunks.npy"));        // (kept, 50, 384)
        return (input.Data, audio.Data, expected.Data, input.Shape[0]);
    }

    private double Worst(UNet unet, string run, int batchSize)
    {
        var (input, audio, expected, frames) = Fixture(run);
        var ours = unet.Predict(input, audio, batchSize);
        double worst = 1;
        for (var k = 0; k < frames; k++)
            worst = Math.Min(worst, Compare.Cosine(ours.AsSpan(k * UNet.OutputLength, UNet.OutputLength), expected.AsSpan(k * UNet.OutputLength, UNet.OutputLength)));
        return worst;
    }

    [RequiresFixtures("cpu-fp32/latents_input_sampled.npy", "cpu-fp32/pred_latents.npy", "cpu-fp32/whisper_chunks.npy", Models = ["unet.fp32.onnx"])]
    public void The_fp32_UNet_matches_the_originals_output_on_the_originals_input()
    {
        using var unet = new UNet(ModelPaths.Path("unet.fp32.onnx"));
        var worst = Worst(unet, "cpu-fp32", 8);
        output.WriteLine($"UNet fp32, 11 frames in batches of 8, against the original's output latents: worst cos {worst:F8}");
        Assert.True(worst >= 0.999, $"worst cos {worst}");
    }

    [RequiresFixtures("cpu-fp32/latents_input_sampled.npy", "cpu-fp32/pred_latents.npy", "cpu-fp32/whisper_chunks.npy", Models = ["unet.fp32.onnx"])]
    public void The_batch_size_does_not_change_the_result()
    {
        using var unet = new UNet(ModelPaths.Path("unet.fp32.onnx"));
        var (input, audio, _, _) = Fixture("cpu-fp32");
        var one = unet.Predict(input, audio, 1);
        var many = unet.Predict(input, audio, 4);
        var cos = Compare.Cosine(one, many);
        output.WriteLine($"UNet fp32, batches of 1 against batches of 4: cos {cos:F8}, max abs {Compare.MaxAbs(one, many):E2}");
        Assert.True(cos >= 0.99999, $"cos {cos}");
    }

    [RequiresFixtures("cuda-fp16/latents_input_sampled.npy", "cuda-fp16/pred_latents.npy", "cpu-fp32/whisper_chunks.npy", Models = ["unet.fp16.onnx"])]
    public void The_fp16_UNet_matches_the_originals_fp16_run()
    {
        using var unet = new UNet(ModelPaths.Path("unet.fp16.onnx"));
        var worst = Worst(unet, "cuda-fp16", 8);
        output.WriteLine($"UNet fp16 (CPU provider), 11 frames, against the original's fp16 run on CUDA: worst cos {worst:F8}");
        Assert.True(worst >= 0.995, $"worst cos {worst}");
    }

    [RequiresFixtures(Models = ["unet.fp32.onnx"])]
    public void Mismatched_inputs_are_refused_before_anything_runs()
    {
        using var unet = new UNet(ModelPaths.Path("unet.fp32.onnx"));
        Assert.Throws<ArgumentException>(() => unet.Predict(new float[10], new float[UNet.AudioLength]));                  // not a whole number of inputs
        Assert.Throws<ArgumentException>(() => unet.Predict(new float[VaeEncoder.UNetInputLength], new float[5]));        // audio for another number of frames
        Assert.Throws<ArgumentOutOfRangeException>(() => unet.Predict(new float[VaeEncoder.UNetInputLength], new float[UNet.AudioLength], 0));
    }
}
