#!/usr/bin/env python3
"""Detection rate of BlazeFace short range and full range on stylised video (change blazeface-full-range, task 4.1).

Development only. Runs MediaPipe's own .tflite models with LiteRT (the environment of `requirements-face.txt`: ai-edge-litert, numpy, pillow) on every 12th
frame of the five versions of the Veritmo spike's music video, and says in how many frames the detector gives a face the Face Landmarker accepts.

    python tools/detection_rate.py --spike <the spike's folder> \\
        --short blaze_face_short_range.tflite --full face_detection_full_range.tflite --task face_landmarker.task --out <folder>

The spike's folder is not in the repository. It holds the five videos (`A-continuous.mp4`, `B-keyframes.mp4`, `C-keyframes-mismo-lugar.mp4`, `D-refresh.mp4`,
`E-refresh-reinicio4.mp4`, 768x416, 25 fps) and `cara.txt`, the spike's own insightface run: per video, the height in px of the face it found in one frame of 12 (or `-`).
A detection counts as RIGHT when the Face Landmarker, run on the region built from it, reports the face present (>= 0.5) and, where insightface found a face,
the landmarks' height is within [0.5, 2.0]x its box height. Faces are classed by that height: 150 px or more (close-up), 60-150 (medium), under 60 (full body).
Where insightface found no face the frame is looked at by eye (the contact sheets): on 2026-12-11, 17 of the 19 were the back of the head and 2 a real close-up.

The detectors are re-implemented here in numpy (anchors, decoding, weighted NMS, the same as MediaPipe's graphs and as the C# `BlazeFaceDetector`), independent of the C# code.
Writes `rows.json` (per frame: reference height and, per detector, the top five detections with score, landmarker presence, height and whether it is right) and
`resultados.txt` into --out. Exit status 1 if the full range detector's rate on faces of 60 px or more is under --min-rate (default 0.90).
"""
import argparse
import json
import math
import os
import statistics
import subprocess
import sys
import tempfile
import zipfile

import numpy as np
from PIL import Image
from ai_edge_litert.interpreter import Interpreter

VIDEOS = {"A": "A-continuous", "B": "B-keyframes", "C": "C-keyframes-mismo-lugar", "D": "D-refresh", "E": "E-refresh-reinicio4"}
W, H = 768, 416
THRESHOLDS = [0.5, 0.4, 0.3, 0.2, 0.1]


def read_reference(spike):
    """cara.txt: per row a time and, for each of the five videos, three columns (cosine, delta E, face height) or three '-'."""
    ref = {k: [] for k in VIDEOS}
    with open(os.path.join(spike, "cara.txt"), encoding="utf-8") as f:
        for line in f:
            t = line.split()
            if len(t) < 6 or not t[0].replace(".", "", 1).isdigit():
                continue
            toks, vals, i = t[1:], [], 0
            while i < len(toks) and len(vals) < 5:
                vals.append(None if toks[i] == "-" else float(toks[i + 2]))
                i += 3
            if len(vals) == 5:
                for k, v in zip(VIDEOS, vals):
                    ref[k].append(v)
    return ref


def read_frames(path):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vf", f"scale={W}:{H}", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.uint8).reshape(-1, H, W, 3)[::12]


def anchors(size, strides, per_cell):
    out = []
    for stride, n in zip(strides, per_cell):
        g = math.ceil(size / stride)
        for y in range(g):
            for x in range(g):
                out += [((x + 0.5) / g, (y + 0.5) / g)] * n
    return np.array(out)


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


def weighted_nms(dets, thr=0.3):
    rest, kept = sorted(dets, key=lambda d: -d["s"]), []
    while rest:
        best = rest[0]
        group = [d for d in rest if iou(best["b"], d["b"]) > thr]
        rest = [d for d in rest if iou(best["b"], d["b"]) <= thr]
        total = sum(d["s"] for d in group)
        kept.append(dict(b=[sum(d["b"][j] * d["s"] for d in group) / total for j in range(4)],
                         k=[(sum(d["k"][j][0] * d["s"] for d in group) / total, sum(d["k"][j][1] * d["s"] for d in group) / total) for j in range(6)], s=best["s"]))
    return kept


class Blaze:
    """One BlazeFace .tflite: 192x192 (full range, 2304 anchors) or 128x128 (short range, 896); the image is letterboxed, black padding, range [-1, 1]."""

    def __init__(self, path, size, anchor_centres):
        self.interp = Interpreter(model_path=path)
        self.interp.allocate_tensors()
        self.size, self.anchors = size, anchor_centres
        self.inp = self.interp.get_input_details()[0]["index"]
        self.outs = {d["shape"][2]: d["index"] for d in self.interp.get_output_details()}   # 16 regressors, 1 scores

    def detect(self, img):
        s = self.size
        scale = s / max(W, H)
        w2, h2 = round(W * scale), round(H * scale)
        padx, pady = (s - w2) / 2, (s - h2) / 2
        canvas = Image.new("RGB", (s, s), (0, 0, 0))
        canvas.paste(Image.fromarray(img).resize((w2, h2), Image.BILINEAR), (round(padx), round(pady)))
        self.interp.set_tensor(self.inp, (np.asarray(canvas, dtype=np.float32) / 127.5 - 1.0)[None])
        self.interp.invoke()
        reg = self.interp.get_tensor(self.outs[16])[0]
        sc = 1 / (1 + np.exp(-np.clip(self.interp.get_tensor(self.outs[1])[0, :, 0].astype(np.float64), -100, 100)))
        ax, ay = self.anchors[:, 0], self.anchors[:, 1]
        cx, cy = reg[:, 0] / s + ax, reg[:, 1] / s + ay
        bw, bh = reg[:, 2] / s, reg[:, 3] / s
        kx = np.stack([reg[:, 4 + 2 * k] / s + ax for k in range(6)], axis=1)
        ky = np.stack([reg[:, 5 + 2 * k] / s + ay for k in range(6)], axis=1)

        def to_img(u, v):
            return (u * s - padx) / scale, (v * s - pady) / scale

        dets = []
        for n in np.argsort(-sc)[:60]:
            if sc[n] < 0.02:
                break
            x0, y0 = to_img(cx[n] - bw[n] / 2, cy[n] - bh[n] / 2)
            x1, y1 = to_img(cx[n] + bw[n] / 2, cy[n] + bh[n] / 2)
            dets.append(dict(b=[x0, y0, x1, y1], k=[to_img(kx[n, j], ky[n, j]) for j in range(6)], s=float(sc[n])))
        return weighted_nms(dets)


class Landmarker:
    """The Face Landmarker over the region built from a detection (rotated by the eye line, longest side times 1.5, 256x256, range [0, 1])."""

    def __init__(self, path):
        self.interp = Interpreter(model_path=path)
        self.interp.allocate_tensors()
        self.inp = self.interp.get_input_details()[0]["index"]
        self.out = {d["name"]: d["index"] for d in self.interp.get_output_details()}   # by name: two outputs have a last dimension of 1

    def run(self, img, det):
        (x0, y0), (x1, y1) = det["k"][0], det["k"][1]
        rot = math.atan2(y1 - y0, x1 - x0)
        b = det["b"]
        side = max(b[2] - b[0], b[3] - b[1]) * 1.5
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        c, s = math.cos(rot), math.sin(rot)
        coef = (side / 256 * c, -side / 256 * s, cx - 0.5 * side * c + 0.5 * side * s, side / 256 * s, side / 256 * c, cy - 0.5 * side * s - 0.5 * side * c)
        crop = Image.fromarray(img).transform((256, 256), Image.AFFINE, coef, Image.BILINEAR)
        self.interp.set_tensor(self.inp, (np.asarray(crop, dtype=np.float32) / 255.0)[None])
        self.interp.invoke()
        raw = self.interp.get_tensor(self.out["Identity"]).reshape(-1, 3)
        flag = float(self.interp.get_tensor(self.out["Identity_1"]).reshape(-1)[0])
        u, v = (raw[:, 0] / 256 - 0.5) * side, (raw[:, 1] / 256 - 0.5) * side
        ys = cy + u * s + v * c
        return 1 / (1 + math.exp(-flag)), float(ys.max() - ys.min())


def size_class(h):
    return "sin cara (insightface)" if h is None else ("<60 px" if h < 60 else ("60-150 px" if h < 150 else ">=150 px"))


def hit(row, model, threshold, top_only):
    dets = [d for d in row[model] if d["s"] >= threshold]
    return any(d["ok"] for d in (dets[:1] if top_only else dets))


def report(rows, min_rate):
    lines = [f"frames {len(rows)}"]
    for top_only in (True, False):
        lines.append("")
        lines.append("== " + ("solo la mejor detección (como el puerto)" if top_only else "cualquiera de las 5 mejores por encima del umbral"))
        lines.append(f"{'grupo':<24}{'n':>5}" + "".join(f"  short@{t:.1f}" for t in THRESHOLDS) + "".join(f"  full@{t:.1f}" for t in THRESHOLDS))
        for g in [">=150 px", "60-150 px", "<60 px", "con cara (todas)", "sin cara (insightface)", "todas"]:
            rs = [r for r in rows if (size_class(r["h"]) != "sin cara (insightface)" if g == "con cara (todas)" else True if g == "todas" else size_class(r["h"]) == g)]
            if rs:
                cells = "".join(f"  {sum(hit(r, m, t, top_only) for r in rs):>3}/{len(rs):<3}" + "  " for m in ("short", "full") for t in THRESHOLDS)
                lines.append(f"{g:<24}{len(rs):>5}" + cells)
    big = [r for r in rows if r["h"] is not None and r["h"] >= 60]
    rates = {m: sum(hit(r, m, 0.5, True) for r in big) for m in ("short", "full")}
    lines += ["", f"caras de 60 px o más (de {H}): {len(big)} fotogramas; con la mejor detección a 0,5: corto {rates['short']} ({rates['short'] / len(big):.1%}), completo {rates['full']} ({rates['full'] / len(big):.1%})"]
    for m in ("short", "full"):
        sc = [max([d["s"] for d in r[m] if d["ok"]], default=0) for r in rows if r["h"] is not None]
        lines.append(f"{m}: puntuación de la detección correcta (cuartiles) {[round(x, 2) for x in statistics.quantiles(sc, n=4)]}")
    ok = rates["full"] / len(big) >= min_rate
    lines.append(f"criterio (completo >= {min_rate:.0%} de las caras de 60 px o más): {'CUMPLE' if ok else 'NO CUMPLE'}")
    return "\n".join(lines), ok


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spike", required=True, help="the spike's folder (the five videos and cara.txt)")
    ap.add_argument("--short", required=True, help="blaze_face_short_range.tflite")
    ap.add_argument("--full", required=True, help="face_detection_full_range.tflite")
    ap.add_argument("--task", required=True, help="MediaPipe's face_landmarker.task (the landmarker is taken out of it)")
    ap.add_argument("--out", required=True, help="where rows.json and resultados.txt go")
    ap.add_argument("--min-rate", type=float, default=0.90)
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)

    ref = read_reference(args.spike)
    short = Blaze(args.short, 128, anchors(128, [8, 16], [2, 6]))
    full = Blaze(args.full, 192, anchors(192, [4], [1]))
    assert len(short.anchors) == 896 and len(full.anchors) == 2304
    rows = []
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(args.task) as z:
        landmarker = Landmarker(z.extract("face_landmarks_detector.tflite", tmp))
        for key, video in VIDEOS.items():
            frames = read_frames(os.path.join(args.spike, video + ".mp4"))
            n = min(len(frames), len(ref[key]))
            for i in range(n):
                row = dict(video=key, frame=i, t=i * 12 / 25, h=ref[key][i])
                for name, det in (("short", short), ("full", full)):
                    res = []
                    for d in det.detect(frames[i])[:5]:
                        p, hh = landmarker.run(frames[i], d)
                        res.append(dict(s=d["s"], p=p, hh=hh, ok=p >= 0.5 and (ref[key][i] is None or 0.5 <= hh / ref[key][i] <= 2.0), b=d["b"]))
                    row[name] = res
                rows.append(row)
            print(key, n, "frames", file=sys.stderr)
    with open(os.path.join(args.out, "rows.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f)
    text, ok = report(rows, args.min_rate)
    with open(os.path.join(args.out, "resultados.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(text)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
