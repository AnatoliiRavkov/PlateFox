"""Choose early exit on validation and time the frozen choice on test crops."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.ctc_decode import read
from platevision.cnn import adaptive_rows, refine_rows
from platevision.model_manager import ModelManager
from platevision.runtime import Network


def main():
    path = Path("local/cnn-v4/ocr-refined.json")
    net = Network(path, ModelManager(offline=True), "cpu", 2, 1)
    val, _ = read("val")
    single = np.stack([p for (p,) in net.run(val)])
    ref = np.stack([p.argmax(-1) for (p,) in refine_rows(net, val)])
    diff = (single.argmax(-1) != ref).any(1)
    conf = single.max(-1).min(-1)
    threshold = next(
        t
        for t in (0.98, 0.99, 0.995, 0.999, 0.9999, 0.99999)
        if not diff[conf >= t].any()
    )
    print("validation", threshold, (conf >= threshold).sum(), len(val), flush=True)
    rows, y = read("test")
    times = [[], []]
    predictions = [None, None]
    for order in [(0, 1), (1, 0), (0, 1)]:
        for k in order:
            start = perf_counter()
            outputs = (
                adaptive_rows(net, rows, threshold) if k else refine_rows(net, rows)
            )
            p = np.stack([o for (o,) in outputs])
            times[k].append(1000 * (perf_counter() - start) / len(rows))
            predictions[k] = np.array(
                ["".join(net.cfg["alphabet"][j] for j in row) for row in p.argmax(-1)]
            )
    for k, texts in enumerate(predictions):
        print(k, (texts == y).sum(), len(y), np.round(times[k], 3), flush=True)
    print("changed", np.sum(predictions[0] != predictions[1]))
    cfg = json.loads(path.read_text(encoding="utf8"))
    cfg["early_exit"] = threshold
    path.with_name("ocr-adaptive.json").write_text(
        json.dumps(cfg, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    main()
