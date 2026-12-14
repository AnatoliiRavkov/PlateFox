"""Select a CTC blank weight on validation and report paired exact counts."""

import json
from pathlib import Path

import numpy as np

from platevision.cnn import ensemble, perspective
from platevision.model_manager import ModelManager
from platevision.ocr import weighted_ctc
from platevision.runtime import Network


def read(split):
    rows, labels = [], []
    for path in sorted(Path("local/autoria/full").glob(split + "-*.npz")):
        with np.load(path) as data:
            rows.extend(data["images"].astype(np.float32)[:, None] / 255)
            labels.extend(data["texts"])
    if not rows:
        raise ValueError("Missing OCR cache")
    return rows, np.asarray(labels)


def main():
    net = Network(
        Path("local/ctc-full/ocr.json"), ModelManager(offline=True), "cpu", 2, 1
    )
    abc = net.cfg["alphabet"]
    blank = abc.index("_")
    selected = None
    for split in ("val", "test"):
        rows, labels = read(split)
        base = None
        best = -1
        for method in (ensemble, perspective):
            outputs = np.stack([o[0] for o in method(net, rows)])
            for weight in (1.0, 0.5, 0.25, 0.1, 0.05, 2.0, 4.0):
                key = method.__name__, weight
                if selected and key not in (selected, ("ensemble", 1.0)):
                    continue
                texts = [weighted_ctc(row, abc, blank, weight)[0] for row in outputs]
                ok = np.asarray(texts) == labels
                if base is None:
                    base = ok
                print(
                    split,
                    key,
                    ok.sum(),
                    (~base & ok).sum(),
                    (base & ~ok).sum(),
                    sum(len(t) != 8 for t in texts),
                )
                if ok.sum() > best:
                    best = ok.sum()
                    choice = key
        if split == "val":
            selected = choice
            path = Path("local/ctc-full/ocr.json")
            cfg = json.loads(path.read_text(encoding="utf8"))
            cfg.update(
                perspective_retry=selected[0] == "perspective", blank_weight=selected[1]
            )
            path.with_name("ocr-tuned.json").write_text(
                json.dumps(cfg, indent=2), encoding="utf8"
            )


if __name__ == "__main__":
    main()
