"""Tune zoom on validation once per frame, then compare on WOG."""
from itertools import product

import cv2
import numpy as np

from benchmarks.detector_threshold import ROOT, PlateRecognizer
from platevision.detector import iou


def score(items, labels):
    """Count matches, false positives and narrow matches at IoU 0.5."""
    boxes = list(labels)
    hits = small = 0
    for item in items:
        overlaps = [iou(item.bbox, b) for b in boxes]
        if overlaps and max(overlaps) >= .5:
            box = boxes.pop(int(np.argmax(overlaps)))
            hits += 1
            small += int(box[2] - box[0] < 48)
    return np.array([hits, len(items) - hits, small])


def sweep(det, split, grid):
    paths = sorted(ROOT.glob(split + "-*.npz"))
    totals = {key: np.zeros(3, dtype=int) for key in grid}
    seen = set()
    count = 0
    for path in paths:
        with np.load(path) as data:
            groups = np.split(data["quads"], np.cumsum(data["counts"])[:-1])
            for im, labels, key in zip(data["images"], groups, data["hashes"], strict=True):
                if key in seen:
                    continue
                seen.add(key)
                count += len(labels)
                boxes = [np.r_[p.min(0), p.max(0)] for p in labels]
                base, extra = det._zoom_candidates([cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)])
                cache = {}
                for params in totals:
                    items = det._merge_zoom(base, extra, *params)[0] if params else base[0]
                    signature = tuple(d.bbox for d in items)
                    if signature not in cache:
                        cache[signature] = score(items, boxes)
                    totals[params] += cache[signature]
    if not count:
        raise ValueError(f"Missing labels for {split}")
    return totals, count


def run(det):
    original = (.25, .4)
    grid = [None, *product((.25, .4, .55, .7), (.4, .5, .6, .7, .8, .9))]
    val, count = sweep(det, "val", grid)

    def f1(key):
        hits, fp, _ = val[key]
        return 2 * hits / (count + hits + fp)

    best = max(grid, key=f1)
    print("hits, false positives, small hits", flush=True)
    for key in dict.fromkeys([None, original, best]):
        print("val", key, val[key], round(f1(key), 5), flush=True)
    print("WOG", sweep(det, "test_wog", [None, original, best])[0])


if __name__ == "__main__":
    with PlateRecognizer(detector_manifest=ROOT / "full/detector.json", offline=True,
                         device="cpu", preprocessing="opencv", intra_op_num_threads=2) as reader:
        run(reader.detector)
