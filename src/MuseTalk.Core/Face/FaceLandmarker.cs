using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using MuseTalk.Core.Video;

namespace MuseTalk.Core.Face;

/// <summary>The 478 landmarks of one face in image pixels (z in pixels of the face, as MediaPipe scales it), the presence probability and the region they came from.</summary>
public sealed record FaceLandmarks(float[] X, float[] Y, float[] Z, double Presence, RotatedRect Roi)
{
    public const int Count = 478;

    /// <summary>True when nothing found the face in this frame and these are the last good frame's landmarks (<see cref="FaceTracker"/>'s hold).</summary>
    public bool Followed { get; init; }
}

/// <summary>Finds faces in a frame (BlazeFace): behind an interface so that the tracking logic can be tested with scripted answers.</summary>
public interface IFaceDetector : IDisposable
{
    /// <summary>All faces found, best first, in image pixels.</summary>
    IReadOnlyList<FaceDetection> Detect(RgbFrame image);
}

/// <summary>Landmarks of the face in a region of a frame (the Face Landmarker).</summary>
public interface IFaceLandmarker : IDisposable
{
    FaceLandmarks Run(RgbFrame image, RotatedRect roi);
}

/// <summary>
/// MediaPipe's Face Landmarker (256x256 input in [0, 1], 478 points) over an aligned crop of the face, projected back into the image,
/// and the next frame's region computed from the landmarks (MediaPipe's tracking mode).
/// </summary>
public sealed class FaceLandmarker : IFaceLandmarker
{
    public const int InputSize = 256;
    public const double RoiScale = 1.5;
    /// <summary>Indices of the outer eye corners in the mesh, used for the rotation of the region (right eye of the subject, then left).</summary>
    public const int EyeStart = 33, EyeEnd = 263;

    private readonly InferenceSession _session;
    private readonly string _input;

    public FaceLandmarker(string modelPath, SessionOptions? options = null)
    {
        _session = options is null ? new InferenceSession(modelPath) : new InferenceSession(modelPath, options);
        _input = _session.InputNames[0];
    }

    /// <summary>The region of a detected face, as MediaPipe makes it: rotated so that the eye line is level, the longest side of the box squared, times 1.5.</summary>
    public static RotatedRect RoiFromDetection(FaceDetection d)
    {
        var (x0, y0) = d.Keypoints[0];
        var (x1, y1) = d.Keypoints[1];
        var rotation = NormalizeAngle(Math.Atan2(y1 - y0, x1 - x0));
        var side = Math.Max(d.XMax - d.XMin, d.YMax - d.YMin) * RoiScale;
        return new RotatedRect((d.XMin + d.XMax) / 2, (d.YMin + d.YMax) / 2, side, side, rotation);
    }

    /// <summary>The region for the next frame, from this frame's landmarks: their bounding box, squared and scaled, rotated by the eye line.</summary>
    public static RotatedRect RoiFromLandmarks(FaceLandmarks l)
    {
        var rotation = NormalizeAngle(Math.Atan2(l.Y[EyeEnd] - l.Y[EyeStart], l.X[EyeEnd] - l.X[EyeStart]));
        // the bounding box is taken in the rotated frame, so that it follows the face when it is tilted
        double cos = Math.Cos(-rotation), sin = Math.Sin(-rotation);
        double minU = double.MaxValue, maxU = double.MinValue, minV = double.MaxValue, maxV = double.MinValue;
        for (var i = 0; i < FaceLandmarks.Count; i++)
        {
            double u = l.X[i] * cos - l.Y[i] * sin, v = l.X[i] * sin + l.Y[i] * cos;
            minU = Math.Min(minU, u); maxU = Math.Max(maxU, u); minV = Math.Min(minV, v); maxV = Math.Max(maxV, v);
        }
        double cu = (minU + maxU) / 2, cv = (minV + maxV) / 2;
        var side = Math.Max(maxU - minU, maxV - minV) * RoiScale;
        // back to image coordinates
        return new RotatedRect(cu * Math.Cos(rotation) - cv * Math.Sin(rotation), cu * Math.Sin(rotation) + cv * Math.Cos(rotation), side, side, rotation);
    }

    /// <summary>Runs the landmarker on the region; the landmarks come back in image pixels.</summary>
    public FaceLandmarks Run(RgbFrame image, RotatedRect roi)
    {
        var pixels = ImageSampler.Sample(image, roi, InputSize, InputSize, 0f, 1f);
        using var results = _session.Run([NamedOnnxValue.CreateFromTensor(_input, new DenseTensor<float>(pixels, [1, InputSize, InputSize, 3]))]);
        var raw = results.First(r => r.Name == "Identity").AsTensor<float>().ToArray();     // (1, 1, 1, 1434)
        var flag = results.First(r => r.Name == "Identity_1").AsTensor<float>().ToArray()[0]; // a logit

        double cos = Math.Cos(roi.Rotation), sin = Math.Sin(roi.Rotation);
        var x = new float[FaceLandmarks.Count];
        var y = new float[FaceLandmarks.Count];
        var z = new float[FaceLandmarks.Count];
        for (var i = 0; i < FaceLandmarks.Count; i++)
        {
            double u = (raw[3 * i] / InputSize - 0.5) * roi.Width, v = (raw[3 * i + 1] / InputSize - 0.5) * roi.Height;
            x[i] = (float)(roi.CenterX + u * cos - v * sin);
            y[i] = (float)(roi.CenterY + u * sin + v * cos);
            z[i] = (float)(raw[3 * i + 2] / InputSize * roi.Width);
        }
        return new FaceLandmarks(x, y, z, 1.0 / (1.0 + Math.Exp(-flag)), roi);
    }

    private static double NormalizeAngle(double a)
    {
        while (a > Math.PI) a -= 2 * Math.PI;
        while (a <= -Math.PI) a += 2 * Math.PI;
        return a;
    }

    public void Dispose() => _session.Dispose();
}

/// <summary>
/// Frame by frame: the detector finds the face on the first frame and again only when the landmarker's presence drops below 0.5;
/// in between, the landmarker is run on the region computed from the previous frame's landmarks (design D1.3 of port-musetalk).
/// When neither the tracking nor the detector gives a face, the last good face is followed for at most <paramref name="hold"/> consecutive frames
/// (its landmarks come back flagged <see cref="FaceLandmarks.Followed"/>, and the next frame tries again from its region); past that, or with
/// <paramref name="hold"/> 0, <see cref="Process"/> gives null (blazeface-full-range, D3).
/// </summary>
public sealed class FaceTracker(IFaceDetector detector, IFaceLandmarker landmarker, int hold = 0) : IDisposable
{
    public const double PresenceThreshold = 0.5;
    /// <summary>How many consecutive frames follow the last good face by default in a run (about half a second at 25 fps): the owner can change it (<c>--face-hold</c>).</summary>
    public const int DefaultHold = 12;
    private RotatedRect? _roi;
    private FaceLandmarks? _lastGood;
    private int _followedInARow;

    /// <summary>Detections that were needed so far (the first frame and every loss of the face).</summary>
    public int Detections { get; private set; }

    /// <summary>Frames that followed the last good face so far.</summary>
    public int Followed { get; private set; }

    public FaceLandmarks? Process(RgbFrame frame)
    {
        if (_roi is { } roi)
        {
            var tracked = landmarker.Run(frame, roi);
            if (tracked.Presence >= PresenceThreshold) return Found(tracked);
            _roi = null; // lost: look again
        }

        var faces = detector.Detect(frame);
        Detections++;
        if (faces.Count > 0)
        {
            var first = landmarker.Run(frame, FaceLandmarker.RoiFromDetection(faces[0]));
            if (first.Presence >= PresenceThreshold) return Found(first);
        }

        // no face in this frame: follow the last good one for a while
        if (_lastGood is { } last && _followedInARow < hold)
        {
            _followedInARow++;
            Followed++;
            _roi = FaceLandmarker.RoiFromLandmarks(last);   // the next frame tries the landmarker from the last good face's region again
            return last with { Followed = true };
        }
        return null;
    }

    private FaceLandmarks Found(FaceLandmarks landmarks)
    {
        _roi = FaceLandmarker.RoiFromLandmarks(landmarks);
        _lastGood = landmarks;
        _followedInARow = 0;
        return landmarks;
    }

    public void Dispose()
    {
        detector.Dispose();
        landmarker.Dispose();
    }
}
