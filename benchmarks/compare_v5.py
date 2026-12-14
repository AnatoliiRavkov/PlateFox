"""Compare deployed candidate pairs without printing plate labels."""

from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np

from benchmarks.ua_originals import canonical, iou, samples
from benchmarks.ua_road import dataset
from platevision import PlateRecognizer
from platevision.cnn import perspective


def report(name, scores):
    a, b = np.asarray(scores, dtype=bool).T
    print(name, len(a), a.sum(), b.sum(), (~a & b).sum(), (a & ~b).sum(), flush=True)


def road(name, rows, readers):
    results = []
    for data, label, box in rows:
        pair = []
        for reader in readers:
            found = reader.recognize(data)
            if box is None:
                pair.append([p.text for p in found] == [label])
            else:
                pair.append(
                    any(
                        iou(box, p.bbox) >= 0.5 and canonical(p.text) == label
                        for p in found
                    )
                )
        results.append(pair)
    report(name, results)


def main():
    with ExitStack() as stack:
        readers = [
            stack.enter_context(
                PlateRecognizer(
                    detector_manifest="local/detection-v2/full/detector.json",
                    ocr_manifest=ocr,
                    compact_ocr_manifest=f"local/compact/{compact}/ocr.json",
                    recover=True,
                    adaptive_zoom=True,
                    offline=True,
                    device="cpu",
                    preprocessing="opencv",
                    intra_op_num_threads=2,
                )
            )
            for ocr, compact in [
                ("local/cnn-v4/ocr-perspective.json", "experiment"),
                ("local/cnn-v5/ocr.json", "v3"),
            ]
        ]
        print("set total previous current fixed lost")
        road(
            "one_line",
            (
                (raw, label, None)
                for _, group, label, raw in dataset(Path("local/ua"), False)
                if group == "one_line"
            ),
            readers,
        )
        for name, split, op in [
            ("original", "test", lambda x: x),
            ("blur", "val", lambda x: cv2.GaussianBlur(x, (7, 7), 1.15)),
            (
                "half",
                "val",
                lambda x: cv2.resize(
                    cv2.resize(x, (64, 12), interpolation=cv2.INTER_AREA), (128, 24)
                ),
            ),
        ]:
            rows = []
            labels = []
            for path in sorted(Path("local/autoria/full").glob(split + "-*.npz")):
                with np.load(path) as data:
                    rows.extend(
                        op(x)[None] for x in data["images"].astype(np.float32) / 255
                    )
                    labels.extend(data["texts"])
            scores = []
            for reader in readers:
                net = reader.ocr.net
                scores.append(
                    [
                        "".join(net.cfg["alphabet"][k] for k in out[0].argmax(1))
                        == label
                        for out, label in zip(
                            perspective(net, rows), labels, strict=True
                        )
                    ]
                )
            report(name, np.asarray(scores).T)
        road("compact", samples(), readers)


if __name__ == "__main__":
    main()
