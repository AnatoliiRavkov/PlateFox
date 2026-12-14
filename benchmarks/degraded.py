"""Synthetic stress tests on fixed source photos, never field metrics."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from benchmarks.ua_road import dataset
from platevision import PlateRecognizer


def degrade(im, kind):
    """Normalize a photo to a 960-square canvas, then apply one perturbation."""
    scale = (360 if kind == "small" else 960) / max(im.shape[:2])
    a = cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    if kind == "dark":
        a = cv2.LUT(a, np.uint8(52 * (np.arange(256) / 255) ** 1.7))
    elif kind == "blur":
        a = cv2.GaussianBlur(a, (9, 9), 2)
    side = 1920 if kind == "wide" else 960
    canvas = np.full((side, side, 3), int(a.mean()), np.uint8)
    h, w = a.shape[:2]
    y, x = (side - h) // 2, (side - w) // 2
    canvas[y : y + h, x : x + w] = a
    return canvas


def main():
    """Measure exact and missing predictions on single-line development frames."""
    p = argparse.ArgumentParser()
    p.add_argument("--recover", action="store_true")
    args = p.parse_args()
    rows = [
        (label, cv2.imdecode(np.frombuffer(data, np.uint8), 1))
        for _, group, label, data in dataset(Path("local/ua"), False)
        if group == "one_line"
    ]
    with PlateRecognizer(
        model="balanced",
        offline=True,
        model_dir="local/road",
        device="cpu",
        preprocessing="opencv",
        intra_op_num_threads=2,
        recover=args.recover,
    ) as r:
        for kind in ["normal", "dark", "blur", "small", "wide"]:
            exact = empty = 0
            for label, im in rows:
                result = r.recognize(degrade(im, kind))
                exact += [p.text for p in result] == [label]
                empty += not result
            print(kind, exact, len(rows), empty, flush=True)


if __name__ == "__main__":
    main()
