using MuseTalk.Core.Audio;
using MuseTalk.Core.Blend;
using MuseTalk.Core.Face;
using MuseTalk.Core.Latents;
using MuseTalk.Core.Video;

namespace MuseTalk.Tests.Support;

/// <summary>The face box a variant used and the 256x256 face our network chain made from its crop.</summary>
public sealed record Generated(FaceBox Box, RgbFrame Face);

/// <summary>
/// The whole chain of the port on the fixture clip with the replacement face stage, built once for all the tests that need it (it takes about half a minute on the CPU):
/// the clip's frames, the tracked landmarks of every frame, and the audio windows of the kept frames from our own chain (resampler, log-mel, whisper) from the 44.1 kHz stem.
/// </summary>
public sealed class ReplacementChain : IDisposable
{
    public const string Detector = "face_detector_full_range.onnx", Landmarker = "face_landmarker.onnx", Whisper = "whisper_tiny_encoder.fp32.onnx";
    public const string VaeEnc = "vae_encoder.fp32.onnx", VaeDec = "vae_decoder.fp32.onnx", Unet = "unet.fp32.onnx";
    public static readonly string[] Models = [Detector, Landmarker, Whisper, VaeEnc, VaeDec, Unet];
    public static readonly string[] Files = ["clip.mp4", "voice.wav", "cpu-fp32/frame_indices.npy", "cpu-fp32/blend_boxes.npy", "cpu-fp32/boxes_original.npy"];

    private static readonly Lazy<ReplacementChain> Shared = new(() => new ReplacementChain());
    public static ReplacementChain Instance => Shared.Value;

    public int[] Kept { get; }
    public List<RgbFrame> Frames { get; }
    public List<FaceLandmarks> Landmarks { get; }
    public float[] Chunks { get; }
    public int Height => Frames[0].Height;

    private readonly VaeEncoder _encoder = new(ModelPaths.Path(VaeEnc));
    private readonly UNet _unet = new(ModelPaths.Path(Unet));
    private readonly VaeDecoder _decoder = new(ModelPaths.Path(VaeDec));

    private ReplacementChain()
    {
        Kept = NpyReader.Read(Fixtures.Path("cpu-fp32/frame_indices.npy")).Data.Select(v => (int)v).ToArray();
        var clip = Fixtures.Path("clip.mp4");
        Frames = FfmpegVideo.ReadFrames(clip, FfmpegVideo.Probe(clip)).ToList();

        var wav = WavReader.Read(Fixtures.Path("voice.wav"));
        var audio = PolyphaseResampler.Resample(wav.Samples, wav.SampleRate, 16000);
        float[] windows;
        using (var whisper = new WhisperEncoder(ModelPaths.Path(Whisper)))
            windows = WhisperWindows.Build(whisper.Extract(audio), audio.Length, 25).Windows;
        Chunks = Kept.SelectMany(f => windows.AsSpan(f * UNet.AudioLength, UNet.AudioLength).ToArray()).ToArray();

        using var tracker = new FaceTracker(new BlazeFaceDetector(ModelPaths.Path(Detector)), new FaceLandmarker(ModelPaths.Path(Landmarker)));
        Landmarks = Frames.Select(f => tracker.Process(f) ?? throw new InvalidOperationException("no face")).ToList();
    }

    /// <summary>For each kept frame: crop of the box <paramref name="boxOf"/> gives (index into <see cref="Kept"/>), the VAE, the UNet and the decoder.</summary>
    public Generated[] Generate(Func<int, FaceBox> boxOf)
    {
        var used = Kept.Select((_, i) => boxOf(i)).ToArray();
        var crops = Kept.Select((f, i) => FaceCrop.Extract(Frames[f], used[i])).ToList();
        var faces = _decoder.Decode(_unet.Predict(_encoder.Encode(crops), Chunks));
        return used.Select((b, i) => new Generated(b, faces[i])).ToArray();
    }

    private Generated[]? _replacement;

    /// <summary>The faces generated from the boxes of the replacement landmarks (the port's real configuration), made once.</summary>
    public Generated[] Replacement => _replacement ??= Generate(i => FaceBoxRule.FromLandmarks(Landmarks[Kept[i]], 0)!.Value);

    /// <summary>The blend of a frame with the landmark mask (the port's default).</summary>
    public RgbFrame BlendWithLandmarkMask(int frame, Generated g)
    {
        var face = FaceBlender.WithMargin(g.Box, Height);
        var crop = FaceBlender.CropBox(face);
        var mask = FaceBlender.Feather(LandmarkMask.Region(Landmarks[frame], face, crop), face, crop);
        return FaceBlender.Blend(Frames[frame], g.Face, face, crop, mask);
    }

    public void Dispose() { _encoder.Dispose(); _unet.Dispose(); _decoder.Dispose(); }
}
