using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using MuseTalk.Core.Video;

namespace MuseTalk.Core.Face;

/// <summary>A detected face: box and the six keypoints (right eye, left eye, nose tip, mouth, right and left ear tragion), in image pixels.</summary>
public sealed record FaceDetection(double XMin, double YMin, double XMax, double YMax, (double X, double Y)[] Keypoints, double Score);

/// <summary>
/// One of MediaPipe's two BlazeFace detectors: what differs between them is the input size and the anchors (the network's output has the same shape per anchor).
/// Short range: 128x128, strides 8, 16, 16, 16 with two anchors per cell (896). Full range: 192x192, one stride-4 layer with one anchor per cell (2304:
/// <c>face_detection_full_range</c> has <c>interpolated_scale_aspect_ratio</c> 0, so no second anchor). Anchors are of fixed size, so only their centres matter.
/// </summary>
public sealed class BlazeFaceVariant
{
    public string Name { get; }
    public int InputSize { get; }
    /// <summary>The centres of the anchors, in [0, 1], in the order of the network's outputs.</summary>
    public (double X, double Y)[] Anchors { get; }
    public int AnchorCount => Anchors.Length;

    public static BlazeFaceVariant ShortRange { get; } = new("short range", 128, [8, 16, 16, 16], 2);
    public static BlazeFaceVariant FullRange { get; } = new("full range", 192, [4], 1);

    private BlazeFaceVariant(string name, int inputSize, int[] strides, int anchorsPerLayer)
    {
        Name = name;
        InputSize = inputSize;
        var anchors = new List<(double, double)>();
        var layer = 0;
        while (layer < strides.Length)
        {
            var perCell = 0;
            var same = layer;
            while (same < strides.Length && strides[same] == strides[layer])
            {
                perCell += anchorsPerLayer; // the layers of one stride share their grid
                same++;
            }
            var size = (int)Math.Ceiling((double)inputSize / strides[layer]);
            for (var y = 0; y < size; y++)
                for (var x = 0; x < size; x++)
                    for (var a = 0; a < perCell; a++)
                        anchors.Add(((x + 0.5) / size, (y + 0.5) / size));
            layer = same;
        }
        Anchors = [.. anchors];
    }

    /// <summary>The variant a model file is, from the size of its input (the networks are told apart by it).</summary>
    public static BlazeFaceVariant ForInputSize(int size) => size == ShortRange.InputSize ? ShortRange : size == FullRange.InputSize ? FullRange
        : throw new InvalidDataException($"a BlazeFace model with a {size}x{size} input is neither the short range (128) nor the full range (192) detector");
}

/// <summary>
/// BlazeFace (MediaPipe's face detector, either range: the model file says which), with the anchors, decoding and weighted non-maximum suppression
/// of MediaPipe's <c>face_detection</c> graphs. The image is letterboxed into a square (zero padding).
/// </summary>
public sealed class BlazeFaceDetector : IFaceDetector
{
    /// <summary>The short range detector's constants, kept for the code and tests that predate the full range one.</summary>
    public const int InputSize = 128;
    public const int AnchorCount = 896;
    public const double MinScore = 0.5;
    public const double NmsOverlap = 0.3;

    private readonly InferenceSession _session;
    private readonly string _input;

    public BlazeFaceVariant Variant { get; }

    public BlazeFaceDetector(string modelPath, SessionOptions? options = null)
    {
        _session = options is null ? new InferenceSession(modelPath) : new InferenceSession(modelPath, options);
        _input = _session.InputNames[0];
        Variant = BlazeFaceVariant.ForInputSize(_session.InputMetadata[_input].Dimensions[1]);   // NHWC
    }

    /// <summary>The short range detector's anchors.</summary>
    public static (double X, double Y)[] Anchors => BlazeFaceVariant.ShortRange.Anchors;

    /// <summary>All faces found (best first), in image pixels. Empty if none reaches the score.</summary>
    public IReadOnlyList<FaceDetection> Detect(RgbFrame image)
    {
        // letterbox: the longest side of the image fills the square, the rest is zero (black)
        var side = Math.Max(image.Width, image.Height);
        var rect = new RotatedRect(image.Width / 2.0, image.Height / 2.0, side, side, 0);
        var size = Variant.InputSize;
        var pixels = ImageSampler.Sample(image, rect, size, size, -1f, 1f);
        // a zero pixel of the padding must be -1 after the mapping, which Sample already does (value 0 -> low)

        using var results = _session.Run([NamedOnnxValue.CreateFromTensor(_input, new DenseTensor<float>(pixels, [1, size, size, 3]))]);
        // the two outputs are told apart by shape: (1, anchors, 16) are the regressors, (1, anchors, 1) the scores (their names differ between the two models)
        var tensors = results.Select(r => r.AsTensor<float>()).ToList();
        var regressors = tensors.First(t => t.Dimensions[2] == 16).ToArray();
        var scores = tensors.First(t => t.Dimensions[2] == 1).ToArray();
        return Decode(regressors, scores, rect, Variant);
    }

    /// <summary>Decoding and suppression, apart from the network so that it can be tested (short range).</summary>
    public static IReadOnlyList<FaceDetection> Decode(float[] regressors, float[] scores, RotatedRect squareInImage) => Decode(regressors, scores, squareInImage, BlazeFaceVariant.ShortRange);

    public static IReadOnlyList<FaceDetection> Decode(float[] regressors, float[] scores, RotatedRect squareInImage, BlazeFaceVariant variant)
    {
        var anchors = variant.Anchors;
        var inputSize = variant.InputSize;
        var left = squareInImage.CenterX - squareInImage.Width / 2;
        var top = squareInImage.CenterY - squareInImage.Height / 2;
        var candidates = new List<FaceDetection>();
        for (var i = 0; i < variant.AnchorCount; i++)
        {
            var score = 1.0 / (1.0 + Math.Exp(-Math.Clamp((double)scores[i], -100.0, 100.0)));
            if (score < MinScore) continue;
            var o = i * 16;
            var (ax, ay) = anchors[i];
            double xc = regressors[o] / inputSize + ax, yc = regressors[o + 1] / inputSize + ay; // fixed-size anchors: w = h = 1
            double w = regressors[o + 2] / inputSize, h = regressors[o + 3] / inputSize;
            var keypoints = new (double, double)[6];
            for (var k = 0; k < 6; k++)
                keypoints[k] = (left + (regressors[o + 4 + 2 * k] / inputSize + ax) * squareInImage.Width,
                                top + (regressors[o + 5 + 2 * k] / inputSize + ay) * squareInImage.Height);
            candidates.Add(new FaceDetection(left + (xc - w / 2) * squareInImage.Width, top + (yc - h / 2) * squareInImage.Height,
                                             left + (xc + w / 2) * squareInImage.Width, top + (yc + h / 2) * squareInImage.Height, keypoints, score));
        }
        return WeightedNms(candidates);
    }

    /// <summary>MediaPipe's WEIGHTED suppression: each kept detection is the score-weighted mean of those that overlap it (IoU above the threshold).</summary>
    public static List<FaceDetection> WeightedNms(List<FaceDetection> detections)
    {
        var remaining = detections.OrderByDescending(d => d.Score).ToList();
        var kept = new List<FaceDetection>();
        while (remaining.Count > 0)
        {
            var best = remaining[0];
            var group = remaining.Where(d => Iou(best, d) > NmsOverlap).ToList();
            remaining = remaining.Where(d => Iou(best, d) <= NmsOverlap).ToList();

            var total = group.Sum(d => d.Score);
            double X(Func<FaceDetection, double> f) => group.Sum(d => f(d) * d.Score) / total;
            var keypoints = new (double X, double Y)[6];
            for (var k = 0; k < 6; k++)
            {
                var kk = k;
                keypoints[k] = (X(d => d.Keypoints[kk].X), X(d => d.Keypoints[kk].Y));
            }
            kept.Add(new FaceDetection(X(d => d.XMin), X(d => d.YMin), X(d => d.XMax), X(d => d.YMax), keypoints, best.Score));
        }
        return kept;
    }

    private static double Iou(FaceDetection a, FaceDetection b)
    {
        var w = Math.Min(a.XMax, b.XMax) - Math.Max(a.XMin, b.XMin);
        var h = Math.Min(a.YMax, b.YMax) - Math.Max(a.YMin, b.YMin);
        if (w <= 0 || h <= 0) return 0;
        var inter = w * h;
        return inter / ((a.XMax - a.XMin) * (a.YMax - a.YMin) + (b.XMax - b.XMin) * (b.YMax - b.YMin) - inter);
    }

    public void Dispose() => _session.Dispose();
}
