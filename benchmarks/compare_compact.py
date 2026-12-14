"""Compare v4 with the compact candidate using shared full-resolution detections."""

from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.ua_originals import canonical, iou, samples
from benchmarks.ua_road import dataset
from platevision import PlateRecognizer
from platevision.recognizer import read_bgr


def compare(readers, rows):
    transitions = np.zeros((2, 2), dtype=int)
    for raw, label, box in rows:
        frame = read_bgr(raw)
        detections = readers[0]._detect([frame])
        outcomes = []
        for reader in readers:
            results = reader._predict([frame], detections, perf_counter())[0]
            if box is None:
                correct = [p.text for p in results] == [label]
            else:
                correct = any(
                    iou(p.bbox, box) >= 0.5 and canonical(p.text) == label
                    for p in results
                )
            outcomes.append(int(correct))
        transitions[tuple(outcomes)] += 1
    misses, fixed, lost, both = transitions.ravel().tolist()
    if not transitions.sum():
        raise ValueError("Empty benchmark")
    print(
        {
            "total": misses + fixed + lost + both,
            "v4": both + lost,
            "candidate": both + fixed,
            "fixed": fixed,
            "lost": lost,
        },
        flush=True,
    )


def main():
    options = {
        "detector_manifest": "local/detection-v2/full/detector.json",
        "adaptive_zoom": True,
        "ua_stacked": True,
        "offline": True,
        "preprocessing": "opencv",
        "intra_op_num_threads": 2,
    }
    with (
        PlateRecognizer(
            ocr_manifest="local/cnn-v4/ocr-perspective.json", **options
        ) as parent,
        PlateRecognizer(
            ocr_manifest="local/compact/experiment/ocr.json", **options
        ) as candidate,
    ):
        readers = [parent, candidate]
        print("One line", flush=True)
        compare(
            readers,
            (
                (raw, l, None)
                for _, g, l, raw in dataset(Path("local/ua"), False)
                if g == "one_line"
            ),
        )
        print("AUTO.RIA", flush=True)
        compare(readers, samples())


if __name__ == "__main__":
    main()
