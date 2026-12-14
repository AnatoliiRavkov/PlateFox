"""Evaluate exported CTC and v4 on identical original AUTO.RIA test tensors."""

import argparse
import itertools
from pathlib import Path

import numpy as np

from platevision.cnn import ensemble, perspective
from platevision.model_manager import ModelManager
from platevision.ocr import decode
from platevision.runtime import Network


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    folder = Path("local/ctc-full" if args.full else "local/ctc-pilot")
    rows, labels = [], []
    for path in sorted(Path("local/autoria/full").glob("test-*.npz")):
        with np.load(path) as d:
            rows.extend(d["images"].astype(np.float32)[:, None] / 255)
            labels.extend(d["texts"])
    if not rows:
        raise ValueError("Missing OCR test cache")
    repeats = np.array([any(a == b for a, b in itertools.pairwise(s)) for s in labels])
    for path in [Path("local/cnn-v4/ocr-perspective.json"), folder / "ocr.json"]:
        net = Network(path, ModelManager(offline=True), "cpu", 2, 1)
        abc = net.cfg["alphabet"]
        ctc = net.cfg["decoder"] == "ctc"
        outputs = ensemble(net, rows) if ctc else perspective(net, rows)
        texts = [
            decode(out[0], abc, abc.index("_") if ctc else None, ctc)[0]
            for out in outputs
        ]
        assert len(texts) == len(labels)
        ok = np.array(texts) == labels
        print(path, ok.sum(), len(labels), "repeats", ok[repeats].sum(), repeats.sum())


if __name__ == "__main__":
    main()
