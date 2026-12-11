using System.Diagnostics;
using Microsoft.ML.OnnxRuntime;
using MuseTalk.Core.Audio;
using MuseTalk.Core.Blend;
using MuseTalk.Core.Face;
using MuseTalk.Core.Latents;
using MuseTalk.Core.Video;

namespace MuseTalk.Core.Pipeline;

/// <param name="ColorStrength">Lip colour match, 0 (off) to 1 (default).</param>
/// <param name="BboxShift">MuseTalk's <c>bbox_shift</c>: pixels the upper edge of the face box moves (positive: down, a smaller mouth region).</param>
/// <param name="BatchSize">Frames per UNet run, and the number of frames held in memory at a time besides the model's own.</param>
/// <param name="FaceHold">Consecutive frames that may follow the last good face when no face is found (0: none); past that the frames are written as they came.</param>
public sealed record LipSyncOptions(string Video, string Audio, string Output, double ColorStrength = 1.0, int BboxShift = 0, int BatchSize = UNet.DefaultBatchSize,
                                    int FaceHold = FaceTracker.DefaultHold);

/// <summary>Seconds spent in each stage.</summary>
public sealed record StageTimings(double Audio, double Tracking, double Vae, double UNet, double Decode, double Blend, double Encode, double Total);

/// <param name="Frames">Frames written: always the input's.</param>
/// <param name="PassedThrough">Frames written as they came, because no face (or no usable face box) was found in them.</param>
/// <param name="Followed">Frames with no face found that were re-synced with the face of the last frame that had one.</param>
public sealed record LipSyncResult(int Frames, double Fps, int Width, int Height, int PassedThrough, double AudioSeconds, double VideoSeconds, StageTimings Timings, int Followed = 0);

/// <summary>
/// The whole run (design D1): the audio first (resample to 16 kHz, whisper features, one window per video frame), then the video frame by frame in batches: track the
/// face, crop, VAE, UNet, decode, paste back through the landmark mask, match the lips' colour, encode. The output has the input's frames, rate, size and duration, always,
/// and no audio. Frames with no face are written untouched; a clip with no face at all is an error.
/// </summary>
public sealed class LipSyncPipeline : ILipSyncRunner
{
    /// <summary>Real or silent audio beyond the video's end that is given to the encoder, so rounding cannot leave the last frame without a window.</summary>
    private const double AudioSlackSeconds = 0.5;
    private const int WhisperRate = 16000;

    private readonly ModelSet _models;
    private readonly Func<SessionOptions?> _sessions;
    private readonly Lazy<WhisperEncoder> _whisper;
    private readonly Lazy<VaeEncoder> _encoder;
    private readonly Lazy<UNet> _unet;
    private readonly Lazy<VaeDecoder> _decoder;
    private readonly Lazy<FaceLandmarker> _outputLandmarker;

    public ModelSet Models => _models;
    public string Device { get; }
    public string RequestedDevice { get; }
    public string? DeviceFallback { get; }

    public IReadOnlyList<string> LoadedModels => new[]
    {
        (_whisper.IsValueCreated, "whisper"), (_encoder.IsValueCreated, "vae_encoder"), (_unet.IsValueCreated, "unet"), (_decoder.IsValueCreated, "vae_decoder"),
        (_outputLandmarker.IsValueCreated || _faceModelsUsed, "face_landmarker"), (_faceModelsUsed, Path.GetFileNameWithoutExtension(_models.FaceDetector)),
    }.Where(m => m.Item1).Select(m => m.Item2).ToList();

    private bool _faceModelsUsed;

    /// <summary>The pipeline on the device <paramref name="device"/> chose (null: the CPU, with the runtime's default options).</summary>
    public LipSyncPipeline(ModelSet models, DeviceSelection? device = null)
    {
        _models = models;
        Device = device?.Device ?? DeviceSelection.Cpu;
        RequestedDevice = device?.Requested ?? DeviceSelection.Cpu;
        DeviceFallback = device?.Fallback;
        _sessions = device is null || device.Device == DeviceSelection.Cpu ? () => null : device.Options;
        _whisper = new(() => new WhisperEncoder(models.Whisper, _sessions()));
        _encoder = new(() => new VaeEncoder(models.VaeEncoder, _sessions()));
        _unet = new(() => new UNet(models.UNet, _sessions()));
        _decoder = new(() => new VaeDecoder(models.VaeDecoder, _sessions()));
        _outputLandmarker = new(() => new FaceLandmarker(models.FaceLandmarker, _sessions()));
    }

    public LipSyncResult Run(LipSyncOptions options, Action<string>? log = null, CancellationToken cancel = default)
    {
        if (options.ColorStrength is < 0 or > 1) throw new ArgumentOutOfRangeException(nameof(options), "the colour strength is between 0 and 1");
        if (options.BatchSize < 1) throw new ArgumentOutOfRangeException(nameof(options), "the batch size is at least 1");
        if (options.FaceHold < 0) throw new ArgumentOutOfRangeException(nameof(options), "the face hold is at least 0");
        if (!File.Exists(options.Video)) throw new FileNotFoundException($"video file not found: {options.Video}", options.Video);
        var missing = _models.Missing();
        if (missing.Count > 0) throw new FileNotFoundException($"models missing in {_models.Folder}: {string.Join(", ", missing)}");

        var total = Stopwatch.StartNew();
        var info = FfmpegVideo.Probe(options.Video);
        var frameCount = FfmpegVideo.CountFrames(options.Video);
        if (frameCount == 0) throw new InvalidDataException($"{options.Video}: no frames");
        var videoSeconds = frameCount / info.Fps;
        log?.Invoke($"device {Device}" + (DeviceFallback is null ? "" : $" (asked for {RequestedDevice}; {DeviceFallback})"));
        log?.Invoke($"video {info.Width}x{info.Height}, {frameCount} frames at {info.Fps:0.###} fps ({videoSeconds:0.##} s)");

        // ---- audio: one window of whisper features per video frame
        var clock = Stopwatch.StartNew();
        var clip = AudioFile.Read(options.Audio);
        var audioSeconds = clip.Seconds;
        var audio16k = PolyphaseResampler.Resample(clip.Samples, clip.SampleRate, WhisperRate);
        // exactly the video's length plus a little: the rest of a longer track is dropped, a shorter one is finished with silence
        var wanted = (int)Math.Ceiling((videoSeconds + AudioSlackSeconds) * WhisperRate);
        if (audio16k.Length != wanted) Array.Resize(ref audio16k, wanted);
        if (Math.Abs(audioSeconds - videoSeconds) > 0.1)   // a few frames of difference between a stem and its clip is normal and not worth a line
            log?.Invoke($"the audio lasts {audioSeconds:0.##} s and the video {videoSeconds:0.##} s: " + (audioSeconds > videoSeconds ? "the end of the audio is dropped" : "the end of the video is silent"));
        var fpsForWindows = Math.Max(1, (int)Math.Round(info.Fps));
        var windows = WhisperWindows.Build(_whisper.Value.Extract(audio16k), audio16k.Length, fpsForWindows);
        var audioTime = clock.Elapsed.TotalSeconds;
        log?.Invoke($"audio {audioSeconds:0.##} s: {windows.Frames} windows for {frameCount} frames ({audioTime:0.#} s)");

        // ---- video, in batches
        double tracking = 0, vae = 0, unetTime = 0, decode = 0, blend = 0, encode = 0;
        var passed = 0;
        var written = 0;
        _faceModelsUsed = true;
        var detector = new BlazeFaceDetector(_models.FaceDetector, _sessions());
        log?.Invoke($"face detector: {detector.Variant.Name} ({Path.GetFileName(_models.FaceDetector)}); a frame with no face follows the previous face for up to {options.FaceHold} frames");
        using var tracker = new FaceTracker(detector, new FaceLandmarker(_models.FaceLandmarker, _sessions()), options.FaceHold);
        using var writer = new VideoWriter(options.Output, info);
        var pending = new List<(RgbFrame Frame, FaceLandmarks? Landmarks, FaceBox? Box, int Index)>();
        var faces = 0;

        void Flush()
        {
            if (pending.Count == 0) return;
            var work = pending.Where(p => p.Box is not null).ToList();
            RgbFrame[] pasted = [];
            if (work.Count > 0)
            {
                clock.Restart();
                var crops = work.Select(p => FaceCrop.Extract(p.Frame, p.Box!.Value)).ToList();
                var latents = _encoder.Value.Encode(crops);
                vae += clock.Elapsed.TotalSeconds;

                clock.Restart();
                var chunks = new float[work.Count * UNet.AudioLength];
                for (var k = 0; k < work.Count; k++)
                    windows.Windows.AsSpan(work[k].Index * UNet.AudioLength, UNet.AudioLength).CopyTo(chunks.AsSpan(k * UNet.AudioLength));
                var predicted = _unet.Value.Predict(latents, chunks, options.BatchSize);
                unetTime += clock.Elapsed.TotalSeconds;

                clock.Restart();
                var generated = _decoder.Value.Decode(predicted);
                decode += clock.Elapsed.TotalSeconds;

                clock.Restart();
                pasted = new RgbFrame[work.Count];
                for (var k = 0; k < work.Count; k++) pasted[k] = PasteBack(work[k].Frame, work[k].Landmarks!, work[k].Box!.Value, generated[k], options.ColorStrength);
                blend += clock.Elapsed.TotalSeconds;
            }

            clock.Restart();
            var next = 0;
            foreach (var p in pending)
            {
                if (p.Box is null) { writer.Write(p.Frame); passed++; }
                else writer.Write(pasted[next++]);
                written++;
            }
            encode += clock.Elapsed.TotalSeconds;
            pending.Clear();
        }

        var noFace = new NoFaceRuns(log);   // runs of frames with no face, said once each

        var index = 0;
        foreach (var frame in FfmpegVideo.ReadFrames(options.Video, info))
        {
            cancel.ThrowIfCancellationRequested();
            clock.Restart();
            var landmarks = tracker.Process(frame);
            tracking += clock.Elapsed.TotalSeconds;
            noFace.Add(index, landmarks);
            FaceBox? box = null;
            if (landmarks is not null && index < windows.Frames) box = FaceBoxRule.FromLandmarks(landmarks, options.BboxShift);
            if (box is not null) faces++;
            pending.Add((frame, landmarks, box, index));
            index++;
            if (pending.Count >= options.BatchSize)
            {
                Flush();
                log?.Invoke($"frame {written}/{frameCount}");
            }
        }
        Flush();
        noFace.Close(index - 1);

        if (written == 0) throw new InvalidDataException($"{options.Video}: no frames could be read");
        if (faces == 0) throw new InvalidDataException($"{options.Video}: no face found in any of the {written} frames");
        if (written != frameCount) log?.Invoke($"note: the container announced {frameCount} frames and {written} were decoded; the output has {written}");
        if (noFace.Followed > 0) log?.Invoke($"{noFace.Followed} of {written} frames had no face and followed the face of the previous one");
        if (passed > 0) log?.Invoke($"{passed} of {written} frames had no usable face and were written as they came");

        writer.Complete();
        var timings = new StageTimings(audioTime, tracking, vae, unetTime, decode, blend, encode, total.Elapsed.TotalSeconds);
        log?.Invoke($"done: {written} frames in {timings.Total:0.#} s");
        return new LipSyncResult(written, info.Fps, info.Width, info.Height, passed, audioSeconds, written / info.Fps, timings, noFace.Followed);
    }

    /// <summary>The generated 256x256 face pasted into the frame through the landmark mask, and the lips matched to the input's colour.</summary>
    private RgbFrame PasteBack(RgbFrame frame, FaceLandmarks landmarks, FaceBox box, RgbFrame generated, double strength)
    {
        var face = FaceBlender.WithMargin(box, frame.Height);
        var crop = FaceBlender.CropBox(face);
        var mask = FaceBlender.Feather(LandmarkMask.Region(landmarks, face, crop), face, crop);
        var blended = FaceBlender.Blend(frame, generated, face, crop, mask);
        if (strength == 0) return blended;

        // the lips are found again in the blended frame, in the region the face was tracked in
        var outputLandmarks = _outputLandmarker.Value.Run(blended, landmarks.Roi);
        return outputLandmarks.Presence < FaceTracker.PresenceThreshold ? blended : LipColor.Match(frame, landmarks, blended, outputLandmarks, strength);
    }

    public void Dispose()
    {
        if (_whisper.IsValueCreated) _whisper.Value.Dispose();
        if (_encoder.IsValueCreated) _encoder.Value.Dispose();
        if (_unet.IsValueCreated) _unet.Value.Dispose();
        if (_decoder.IsValueCreated) _decoder.Value.Dispose();
        if (_outputLandmarker.IsValueCreated) _outputLandmarker.Value.Dispose();
    }
}
