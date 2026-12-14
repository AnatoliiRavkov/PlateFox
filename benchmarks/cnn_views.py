"""Compare the local CNN on identical retained AUTO.RIA crops."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from platevision.cnn import ensemble, perspective
from platevision.model_manager import ModelManager
from platevision.runtime import Network


def main():
    """Write a separate opt-in manifest after evaluating both modes."""
    p = argparse.ArgumentParser()
    p.add_argument("--folder", type=Path, default=Path("local/cnn"))
    folder = p.parse_args().folder
    compare(folder)


def compare(folder):
    """Evaluate a finished model and write opt-in inference manifests."""
    net = Network(folder / "ocr.json", ModelManager(offline=True), "cpu", 2, 1)
    abc = net.cfg["alphabet"]
    net.load()
    report = {}
    for split in ["val", "test"]:
        data = []
        truth = []
        for path in sorted(Path("local/autoria/full").glob(split + "-*.npz")):
            with np.load(path) as d:
                data.extend(d["images"].astype(np.float32)[:, None] / 255)
                truth.extend([[abc.index(c) for c in s] for s in d["texts"]])
        for mode in ["single", "five", "perspective"]:
            start = perf_counter()
            outputs = (
                net.run(data)
                if mode == "single"
                else (perspective if mode == "perspective" else ensemble)(net, data)
            )
            probs = np.stack([out[0] for out in outputs])
            ms = 1000 * (perf_counter() - start) / len(data)
            hit = probs.argmax(2) == truth
            result = {
                "exact": int(hit.all(1).sum()),
                "chars": int(hit.sum()),
                "n": len(hit),
                "ms": round(ms, 3),
            }
            report[split + "_" + mode] = result
            print(split, mode, result)
    (folder / "views.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    (folder / "ocr-perspective.json").write_text(
        json.dumps({**net.cfg, "views": 5, "perspective_retry": True}, indent=2),
        encoding="utf8",
    )
    (folder / "ocr-five.json").write_text(
        json.dumps({**net.cfg, "views": 5}, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    main()
