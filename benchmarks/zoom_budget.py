"""Estimate speed and accuracy tradeoffs for rerunning the detector."""

import cv2
import numpy as np

from benchmarks.tune_zoom import ROOT, PlateRecognizer, score


def sweep(det, split):
    cuts = np.array([0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40])
    totals = np.zeros((len(cuts), 4), int)
    seen = set()
    for path in sorted(ROOT.glob(split + "-*.npz")):
        with np.load(path) as data:
            groups = np.split(data["quads"], np.cumsum(data["counts"])[:-1])
            for im, labels, key in zip(
                data["images"], groups, data["hashes"], strict=True
            ):
                if key in seen:
                    continue
                seen.add(key)
                boxes = [np.r_[p.min(0), p.max(0)] for p in labels]
                scores = [0.0]
                base, extra = det._zoom_candidates(
                    [cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)], scores
                )
                normal = score(base[0], boxes)
                merged = score(det._merge_zoom(base, extra, 0.7, 0.4)[0], boxes)
                retry = cuts <= scores[0]
                totals[:, 0] += retry
                totals[:, 1:] += np.where(retry[:, None], merged, normal)
    print(split, len(seen), totals, flush=True)


if __name__ == "__main__":
    with PlateRecognizer(
        detector_manifest=ROOT / "full/detector.json",
        offline=True,
        device="cpu",
        preprocessing="opencv",
        intra_op_num_threads=2,
    ) as reader:
        for split in ("val", "test_wog"):
            sweep(reader.detector, split)
