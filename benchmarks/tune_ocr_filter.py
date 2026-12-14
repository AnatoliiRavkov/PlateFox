"""Compare OCR filters on matched boxes. No transcription labels required."""
from time import perf_counter

import cv2
import numpy as np

from benchmarks.tune_zoom import ROOT, PlateRecognizer, score


def measure(reader, split, filters):
    totals = {key: np.zeros(3, dtype=int) for key in filters}
    seen = set()
    labels = 0
    for path in sorted(ROOT.glob(split + "-*.npz")):
        with np.load(path) as data:
            groups = np.split(data["quads"], np.cumsum(data["counts"])[:-1])
            for im, quads, key in zip(data["images"], groups, data["hashes"], strict=True):
                if key in seen:
                    continue
                seen.add(key)
                labels += len(quads)
                boxes = [np.r_[p.min(0), p.max(0)] for p in quads]
                frames = [cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)]
                det = reader._detect(frames)
                results = reader._predict(frames, det, perf_counter())[0]
                for pair in filters:
                    items = det[0] if pair is None else [
                        r for r in results if r.recognition_confidence >= pair[0]
                        and r.confidence >= pair[1]
                    ]
                    totals[pair] += score(items, boxes)
    if not labels:
        raise ValueError(f"Missing labels for {split}")
    return totals, labels


def run(reader):
    default = (.7, 0)
    grid = [(a/100, b/100) for a in range(70, 96, 5) for b in range(0, 61, 5)]
    val, labels = measure(reader, "val", [None, *grid])

    def f1(key):
        hits, fp, _ = val[key]
        return 2 * hits / (labels + hits + fp)

    best = max(grid, key=f1)
    selected = list(dict.fromkeys([None, default, best]))
    for key in selected:
        print("val", key, val[key], round(f1(key), 5), flush=True)
    print("WOG", measure(reader, "test_wog", selected)[0])


if __name__ == "__main__":
    with PlateRecognizer(detector_manifest=ROOT / "full/detector.json",
                         ocr_manifest="local/cnn-v4/ocr-perspective.json",
                         adaptive_zoom=True, offline=True, device="cpu",
                         preprocessing="opencv", intra_op_num_threads=2) as reader:
        run(reader)
