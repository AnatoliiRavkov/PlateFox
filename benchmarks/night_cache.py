"""Cache low-threshold detections of the original and light-corrected frames.

Development tool for the low-light retry study. Uses only the cached 512 frames
in local/detection-v2. Output is a pickle consumed by benchmarks.night_eval.
"""
import argparse
import pickle
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from platefox import PlateRecognizer
from platefox.detector import PlateDetector

ROOT = Path("local/detection-v2")


def variants(bgr):
    """Return named light corrections. Each keeps frame geometry."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    out = {}
    for clip, grid in ((2.0, 8), (3.0, 8), (2.0, 4)):
        g = cv2.createCLAHE(clip, (grid, grid)).apply(gray)
        out[f"clahe{clip:g}x{grid}"] = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    for gamma in (0.6, 0.45):
        lut = np.array([round(255 * (i / 255) ** gamma) for i in range(256)], np.uint8)
        out[f"gamma{gamma:g}"] = cv2.LUT(bgr, lut)
    high = float(np.percentile(gray[::4, ::4], 99))
    if 0 < high < 200:
        out["stretch"] = cv2.convertScaleAbs(bgr, alpha=min(5., 235 / high))
    return out


def frames(split):
    seen = set()
    for path in sorted(ROOT.glob(split + "-*.npz"), key=lambda p: int(p.stem.split("-")[-1])):
        with np.load(path) as d:
            groups = np.split(d["quads"], np.cumsum(d["counts"])[:-1])
            for im, labels, key in zip(d["images"], groups, d["hashes"], strict=True):
                if key not in seen:
                    seen.add(key)
                    yield key, im, [np.r_[p.min(0), p.max(0)] for p in labels]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("split")
    parser.add_argument("--profile", default="ua-balanced")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    with PlateRecognizer(model=args.profile, model_dir="local/hub-installed", offline=True,
                         device="cpu", intra_op_num_threads=2) as reader:
        det = reader.detector
        low = PlateDetector(det.net, .05, det.iou)
        records = []
        for key, im, boxes in frames(args.split):
            bgr = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
            rec = {"key": key, "boxes": boxes, "mean": float(im.mean()),
                   "p99": float(np.percentile(im, 99))}
            t = perf_counter()
            rec["profile"] = [(d.bbox, d.confidence) for d in reader.detect(bgr)]
            rec["profile_ms"] = 1000 * (perf_counter() - t)
            rec["det"] = {}
            for name, frame in {"orig": bgr, **variants(bgr)}.items():
                t = perf_counter()
                rec["det"][name] = [(d.bbox, d.confidence) for d in low.detect_batch([frame])[0]]
                rec.setdefault("ms", {})[name] = 1000 * (perf_counter() - t)
            records.append(rec)
    with open(args.out, "wb") as f:
        pickle.dump(records, f)
    print(args.split, args.profile, len(records), "frames")


if __name__ == "__main__":
    main()
