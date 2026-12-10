using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using MuseTalk.Core.Video;

namespace MuseTalk.Core.Face;

/// <summary>A detected face: box and the six keypoints (right eye, left eye, nose tip, mouth, right and left ear tragion), in image pixels.</summary>
public sealed record FaceDetection(double XMin, double YMin, double XMax, double YMax, (double X, double Y)[] Keypoints, double Score);

/// <summary>
/// BlazeFace short range (MediaPipe's face detector, 128x128), with the anchors, decoding and weighted non-maximum suppression
/// of MediaPipe's <c>face_detection_short_range</c> graph. The image is letterboxed into a square (zero padding).
/// </summary>
public sealed class BlazeFaceDetector : IDisposable
{
    public const int InputSize = 128;
    public const int AnchorCount = 896;
    public const double MinScore = 0.5;
    public const double NmsOverlap = 0.3;

    private readonly InferenceSession _session;
    private readonly string _input;
    private static readonly Lazy<(double X, double Y)[]> AnchorCenters = new(BuildAnchors);

    public BlazeFaceDetector(string modelPath, SessionOptions? options = null)
    {
        _session = options is null ? new InferenceSession(modelPath) : new InferenceSession(modelPath, options);
        _input = _session.InputNames[0];
    }

    /// <summary>MediaPipe's SsdAnchorsCalculator for this model: strides 8, 16, 16, 16; two anchors per cell and layer group; fixed size (so only the centres matter), in [0, 1].</summary>
    public static (double X, double Y)[] Anchors => AnchorCenters.Value;

    private static (double X, double Y)[] BuildAnchors()
    {
        int[] strides = [8, 16, 16, 16];
        var anchors = new List<(double, double)>();
        var layer = 0;
        while (layer < strides.Length)
        {
            var perCell = 0;
            var same = layer;
            while (same < strides.Length && strides[same] == strides[layer])
            {
                perCell += 2; // the aspect ratio 1 and the interpolated scale
                same++;
            }
            var size = (int)Math.Ceiling((double)InputSize / strides[layer]);
            for (var y = 0; y < size; y++)
                for (var x = 0; x < size; x++)
                    for (var a = 0; a < perCell; a++)
                        anchors.Add(((x + 0.5) / size, (y + 0.5) / size));
            layer = same;
        }
        return [.. anchors];
    }

    /// <summary>All faces found (best first), in image pixels. Empty if none reaches the score.</summary>
    public IReadOnlyList<FaceDetection> Detect(RgbFrame image)
    {
        // letterbox: the longest side of the image fills the square, the rest is zero (black)
        var side = Math.Max(image.Width, image.Height);
        var rect = new RotatedRect(image.Width / 2.0, image.Height / 2.0, side, side, 0);
        var pixels = ImageSampler.Sample(image, rect, InputSize, InputSize, -1f, 1f);
        // a zero pixel of the padding must be -1 after the mapping, which Sample already does (value 0 -> low)

        using var results = _session.Run([NamedOnnxValue.CreateFromTensor(_input, new DenseTensor<float>(pixels, [1, InputSize, InputSize, 3]))]);
        var regressors = results.First(r => r.Name == "regressors").AsTensor<float>().ToArray();   // (1, 896, 16)
        var scores = results.First(r => r.Name == "classificators").AsTensor<float>().ToArray();   // (1, 896, 1)
        return Decode(regressors, scores, rect);
    }

    /// <summary>Decoding and suppression, apart from the network so that it can be tested.</summary>
    public static IReadOnlyList<FaceDetection> Decode(float[] regressors, float[] scores, RotatedRect squareInImage)
    {
        var anchors = Anchors;
        var left = squareInImage.CenterX - squareInImage.Width / 2;
        var top = squareInImage.CenterY - squareInImage.Height / 2;
        var candidates = new List<FaceDetection>();
        for (var i = 0; i < AnchorCount; i++)
        {
            var score = 1.0 / (1.0 + Math.Exp(-Math.Clamp((double)scores[i], -100.0, 100.0)));
            if (score < MinScore) continue;
            var o = i * 16;
            var (ax, ay) = anchors[i];
            double xc = regressors[o] / InputSize + ax, yc = regressors[o + 1] / InputSize + ay; // fixed-size anchors: w = h = 1
            double w = regressors[o + 2] / InputSize, h = regressors[o + 3] / InputSize;
            var keypoints = new (double, double)[6];
            for (var k = 0; k < 6; k++)
                keypoints[k] = (left + (regressors[o + 4 + 2 * k] / InputSize + ax) * squareInImage.Width,
                                top + (regressors[o + 5 + 2 * k] / InputSize + ay) * squareInImage.Height);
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
