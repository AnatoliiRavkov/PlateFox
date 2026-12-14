"""Warm CPU timings for predecoded real one-line frames."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.ua_road import dataset
from platevision import PlateRecognizer
from platevision.recognizer import read_bgr


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--zoom-threshold", type=float, default=0.1)
    parser.add_argument("--int8", action="store_true")
    args = parser.parse_args()
    rows = [
        (read_bgr(raw), label)
        for _, g, label, raw in dataset(Path("local/ua"), False)
        if g == "one_line"
    ]
    with PlateRecognizer(
        detector_manifest=Path("local/detection-v2")
        / ("int8" if args.int8 else "full")
        / "detector.json",
        zoom_threshold=args.zoom_threshold,
        ocr_manifest="local/cnn-v4/ocr-adaptive.json",
        adaptive_zoom=True,
        offline=True,
        device="cpu",
        preprocessing="opencv",
        intra_op_num_threads=2,
    ) as r:
        r.recognize(rows[0][0])
        print(r.detector.net.load().get_outputs()[0].shape)
        times = []
        answers = []
        for _ in range(3):
            current = []
            for frame, label in rows:
                start = perf_counter()
                groups = r._detect([frame])
                mid = perf_counter()
                out = r._predict([frame], groups, start)[0]
                end = perf_counter()
                times.append([mid - start, end - mid, end - start])
                current.append([p.text for p in out] == [label])
            answers.append(sum(current))
        print("exact", answers, "median, mean, p95 detect/ocr/total ms")
        values = np.array(times) * 1000
        print(
            np.round(
                [
                    np.median(values, 0),
                    values.mean(0),
                    np.percentile(values, 95, axis=0),
                ],
                2,
            )
        )


if __name__ == "__main__":
    main()
