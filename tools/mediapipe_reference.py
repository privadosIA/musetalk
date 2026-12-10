#!/usr/bin/env python3
"""Runs MediaPipe's Face Landmarker (the official task API, VIDEO mode = detect, then track) over a clip and records the 478 landmarks per
frame, in pixels of the frame. They are the reference for the ONNX port (task 2.1) and the input of `fit_landmark_map.py` (design D1.3).

    python tools/mediapipe_reference.py --clip tests/fixtures/clip.mp4 --task face_landmarker.task --out tests/fixtures/landmarks478.npy

Frames are decoded with ffmpeg to RGB, as MuseTalk's original does (`ffmpeg -i clip %08d.png`), so the pixels are the same ones.
Dev tool: needs the `mediapipe` package (tools/requirements-face.txt).
"""
import argparse
import json
import subprocess
import sys

import numpy as np


def probe(clip):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,r_frame_rate", "-of", "json", clip],
        check=True, capture_output=True, text=True).stdout
    s = json.loads(out)["streams"][0]
    num, den = s["r_frame_rate"].split("/")
    return int(s["width"]), int(s["height"]), float(num) / float(den)


def frames(clip, width, height):
    proc = subprocess.Popen(["ffmpeg", "-v", "error", "-i", clip, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    size = width * height * 3
    while True:
        buf = proc.stdout.read(size)
        if len(buf) < size:
            break
        yield np.frombuffer(buf, dtype=np.uint8).reshape(height, width, 3)
    proc.wait()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clip", required=True)
    ap.add_argument("--task", required=True, help="face_landmarker.task (MediaPipe's bundle, pinned by SHA-256 in tools/README.md)")
    ap.add_argument("--out", required=True, help=".npy of shape (N, 478, 3): x, y in pixels, z in pixels of the frame width")
    args = ap.parse_args(argv)

    import mediapipe as mp
    from mediapipe.tasks import python as mp_tasks
    from mediapipe.tasks.python import vision

    width, height, fps = probe(args.clip)
    options = vision.FaceLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_path=args.task),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
        output_face_blendshapes=False,
    )
    rows = []
    with vision.FaceLandmarker.create_from_options(options) as landmarker:
        for i, rgb in enumerate(frames(args.clip, width, height)):
            result = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)), int(round(i * 1000.0 / fps)))
            if not result.face_landmarks:
                sys.exit(f"frame {i}: no face found")
            pts = np.array([[p.x * width, p.y * height, p.z * width] for p in result.face_landmarks[0]], dtype=np.float32)
            if pts.shape != (478, 3):
                sys.exit(f"frame {i}: {pts.shape[0]} landmarks instead of 478")
            rows.append(pts)
    np.save(args.out, np.stack(rows))
    print(f"{len(rows)} frames, {width}x{height}, {fps:g} fps -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
