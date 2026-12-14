"""Controlled distortions on retained validation crops only."""

from pathlib import Path

import cv2
import numpy as np

from platevision.cnn import ensemble, perspective
from platevision.model_manager import ModelManager
from platevision.runtime import Network


def main():
    """Report exact matches and misses per slot for each distortion."""
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, default=Path("local/cnn-v3"))
    args = parser.parse_args()
    net = Network(args.folder / "ocr.json", ModelManager(offline=True), "cpu", 2, 1)
    rows = []
    labels = []
    for path in sorted(Path("local/autoria/full").glob("val-*.npz")):
        with np.load(path) as data:
            rows.extend(data["images"].astype(np.float32) / 255)
            labels.extend(
                [[net.cfg["alphabet"].index(c) for c in text] for text in data["texts"]]
            )
    mat = cv2.getPerspectiveTransform(
        np.float32([[0, 0], [127, 0], [127, 23], [0, 23]]),
        np.float32([[2, 3], [127, -2], [127, 25], [2, 20]]),
    )
    for name, op in [
        ("original", lambda a: a),
        ("blur", lambda a: cv2.GaussianBlur(a, (7, 7), 1.15)),
        (
            "perspective",
            lambda a: cv2.warpPerspective(
                a, mat, (128, 24), borderMode=cv2.BORDER_REPLICATE
            ),
        ),
        (
            "half",
            lambda a: cv2.resize(
                cv2.resize(a, (64, 12), interpolation=cv2.INTER_AREA), (128, 24)
            ),
        ),
    ]:
        inputs = [op(a)[None] for a in rows]
        for method in (ensemble, perspective):
            p = np.stack([out[0] for out in method(net, inputs)])
            bad = p.argmax(2) != labels
            print(name, method.__name__, int((~bad.any(1)).sum()), len(rows))


if __name__ == "__main__":
    main()
