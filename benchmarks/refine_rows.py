"""Paired evaluation of opt-in refinement over v4 perspective."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.ctc_decode import read
from platevision.cnn import perspective, refine_rows
from platevision.model_manager import ModelManager
from platevision.runtime import Network


def main():
    path = Path("local/cnn-v4/ocr-perspective.json")
    net = Network(path, ModelManager(offline=True), "cpu", 2, 1)
    abc = net.cfg["alphabet"]
    for split in ("val", "test"):
        rows, y = read(split)
        list(perspective(net, rows[:32]))
        results = []
        for method in (perspective, refine_rows):
            start = perf_counter()
            out = np.stack([p for (p,) in method(net, rows)])
            latency = 1000 * (perf_counter() - start) / len(rows)
            ok = np.array(["".join(abc[j] for j in r) for r in out.argmax(-1)]) == y
            results.append(ok)
            print(split, method.__name__, ok.sum(), len(y), round(latency, 3))
        a, b = results
        print("fixed/lost", sum(b & ~a), sum(a & ~b))
    cfg = json.loads(path.read_text(encoding="utf8"))
    cfg["refine_rows"] = True
    path.with_name("ocr-refined.json").write_text(
        json.dumps(cfg, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    main()
