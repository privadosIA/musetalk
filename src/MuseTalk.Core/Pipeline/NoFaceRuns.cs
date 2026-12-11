using MuseTalk.Core.Face;

namespace MuseTalk.Core.Pipeline;

/// <summary>
/// Says, once per run of frames with no face found, how many followed the last good face and how many were written as they came (frame numbers are 1-based
/// in the log). Fed frame by frame, in order, with what <see cref="FaceTracker.Process"/> gave.
/// </summary>
public sealed class NoFaceRuns(Action<string>? log)
{
    private int _runStart = -1, _runFollowed, _runPassed, _lastGood = -1;

    /// <summary>Frames of the whole clip that followed the last good face.</summary>
    public int Followed { get; private set; }

    public void Add(int index, FaceLandmarks? landmarks)
    {
        if (landmarks is { Followed: false }) { Close(index - 1); _lastGood = index; return; }
        if (_runStart < 0) _runStart = index;
        if (landmarks is null) _runPassed++; else { _runFollowed++; Followed++; }
    }

    /// <summary>At the end of the clip (the last frame's index), or when a face is found again.</summary>
    public void Close(int lastIndex)
    {
        if (_runStart < 0) return;
        var range = _runStart == lastIndex ? $"frame {_runStart + 1}" : $"frames {_runStart + 1}-{lastIndex + 1}";
        var from = _lastGood >= 0 ? $"the face of frame {_lastGood + 1}" : "no face before";
        string Count(int n) => $"{n} {(n == 1 ? "frame" : "frames")}";
        log?.Invoke(_runFollowed > 0 && _runPassed > 0 ? $"{range}: no face found; the first {_runFollowed} followed {from}, the other {_runPassed} were written as they came"
                  : _runFollowed > 0 ? $"{range}: no face found, following {from} ({Count(_runFollowed)})"
                  : $"{range}: no face found, written as they came ({Count(_runPassed)})");
        _runStart = -1; _runFollowed = _runPassed = 0;
    }
}
