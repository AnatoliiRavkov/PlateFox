"""Paired compact retry benchmark on the same original detections."""

from time import perf_counter

import numpy as np

from benchmarks.ua_originals import PlateRecognizer, canonical, iou, samples
from platevision.recognizer import read_bgr


def main():
    counts = np.zeros((2, 8), int)
    with PlateRecognizer(
        detector_manifest="local/detection-v2/full/detector.json",
        ocr_manifest="local/cnn-v4/ocr-perspective.json",
        compact_ocr_manifest="local/compact/experiment/ocr.json",
        recover=True,
        adaptive_zoom=True,
        offline=True,
        preprocessing="opencv",
        intra_op_num_threads=2,
    ) as reader:
        for i, (raw, label, box) in enumerate(samples()):
            frame = read_bgr(raw)
            before = reader.recognize(frame)
            after = before.copy()
            reader._retry_compact(frame, after, perf_counter())
            a, b = [
                any(
                    canonical(p.text) == label and iou(p.bbox, box) >= 0.5
                    for p in group
                )
                for group in [before, after]
            ]
            counts[i % 2] += [
                1,
                a,
                b,
                b and not a,
                a and not b,
                len(before),
                len(after),
                sum(iou(p.bbox, box) < 0.5 for p in after)
                - sum(iou(p.bbox, box) < 0.5 for p in before),
            ]
    print(
        "targets before after fixed lost outputs_before outputs_after extra_unmatched"
    )
    print(counts)


if __name__ == "__main__":
    main()
