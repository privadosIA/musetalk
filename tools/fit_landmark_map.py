#!/usr/bin/env python3
"""Fits, from data, which MediaPipe Face Landmarker vertices stand for the four quantities MuseTalk's face-box rule uses (design D1.3).

MuseTalk's `get_landmark_and_bbox` (pinned commit) takes 68 face points and uses only:
    x_min  = min x over the 68        x_max = max x over the 68
    y_max  = max y over the 68        y29   = y of point 29 (bbox_shift is added to it)
For each quantity this picks, among the 478 mesh vertices, the vertex (or the mean of two or three vertices) with the smallest mean absolute
distance to the original's value over all the frames, measured along the axis the rule uses (y for y29 and y_max, x for x_min and x_max).

Inputs (both in pixels of the frame, one row per frame, the same frames in the same order):
    --original   .npy (N, 68, 2): the original's landmarks (golden_run.py: `landmarks68.npy`, DWPose, as the original uses them: int32)
    --mediapipe  .npy (N, 478, 2 or 3): MediaPipe's landmarks (mediapipe_reference.py: `landmarks478.npy`)
Output: --out JSON (default tools/landmark_map.json) with, per quantity, the chosen vertex indices and the mean, maximum and mean signed (bias) error.
Exit status 1 if point 29 does not meet the acceptance (mean |dy| <= --accept-mean and maximum <= --accept-max), 0 otherwise.
Dev tool, numpy only. The other three quantities are reported with no gate.
"""
import argparse
import itertools
import json
import sys

import numpy as np

# quantity -> (how to get the original's value from (N, 68, 2), axis of the 478 landmarks: 0 = x, 1 = y)
QUANTITIES = {
    "x_min": (lambda lm: lm[:, :, 0].min(axis=1), 0),
    "x_max": (lambda lm: lm[:, :, 0].max(axis=1), 0),
    "y_max": (lambda lm: lm[:, :, 1].max(axis=1), 1),
    "y29": (lambda lm: lm[:, 29, 1], 1),
}


def errors(candidate, target):
    """candidate (N,), target (N,) -> (mean abs, max abs, mean signed)."""
    d = candidate - target
    return float(np.abs(d).mean()), float(np.abs(d).max()), float(d.mean())


def fit(values, target, top_pairs=60, top_triples=25):
    """values: (N, 478) coordinate along the axis; target: (N,). Returns the best candidate as a dict.

    Exhaustive over single vertices; pairs among the `top_pairs` best singles; triples among the `top_triples` best singles
    (all the triples of 478 vertices would be 18 million, and a mean of vertices far from the best singles does not help)."""
    n_vertices = values.shape[1]
    single = np.abs(values - target[:, None]).mean(axis=0)  # (478,)
    order = np.argsort(single)
    best = None

    def consider(idx):
        nonlocal best
        cand = values[:, list(idx)].mean(axis=1)
        mean_abs, max_abs, bias = errors(cand, target)
        if best is None or (mean_abs, max_abs) < (best["mean_abs"], best["max_abs"]):
            best = {"vertices": [int(i) for i in idx], "mean_abs": mean_abs, "max_abs": max_abs, "bias": bias}

    for i in range(n_vertices):
        consider((i,))
    for idx in itertools.combinations(order[:top_pairs].tolist(), 2):
        consider(idx)
    for idx in itertools.combinations(order[:top_triples].tolist(), 3):
        consider(idx)
    return best


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--original", required=True)
    ap.add_argument("--mediapipe", required=True)
    ap.add_argument("--out", default="tools/landmark_map.json")
    ap.add_argument("--accept-mean", type=float, default=2.0, help="point 29: maximum mean |dy| in pixels (design D1.3)")
    ap.add_argument("--accept-max", type=float, default=4.0, help="point 29: maximum |dy| in pixels (design D1.3)")
    args = ap.parse_args(argv)

    original = np.load(args.original).astype(np.float64)
    mesh = np.load(args.mediapipe).astype(np.float64)
    if original.ndim != 3 or original.shape[1:] != (68, 2):
        sys.exit(f"--original must be (N, 68, 2), got {original.shape}")
    if mesh.ndim != 3 or mesh.shape[1] != 478:
        sys.exit(f"--mediapipe must be (N, 478, 2 or 3), got {mesh.shape}")
    if original.shape[0] != mesh.shape[0]:
        sys.exit(f"different number of frames: {original.shape[0]} against {mesh.shape[0]}")

    result = {"frames": int(original.shape[0]), "quantities": {}}
    for name, (original_value, axis) in QUANTITIES.items():
        result["quantities"][name] = fit(mesh[:, :, axis], original_value(original))

    p29 = result["quantities"]["y29"]
    accepted = p29["mean_abs"] <= args.accept_mean and p29["max_abs"] <= args.accept_max
    result["acceptance_y29"] = {"mean_abs_max": args.accept_mean, "max_abs_max": args.accept_max, "accepted": bool(accepted)}

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    for name, q in result["quantities"].items():
        print(f"{name:6s} vertices {q['vertices']}  mean |d| {q['mean_abs']:.2f} px  max |d| {q['max_abs']:.2f} px  bias {q['bias']:+.2f} px")
    print(f"point 29 {'ACCEPTED' if accepted else 'REJECTED'} (mean <= {args.accept_mean}, max <= {args.accept_max})")
    return 0 if accepted else 1


if __name__ == "__main__":
    sys.exit(main())
