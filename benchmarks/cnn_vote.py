"""Evaluate the fixed confidence gate against v4 using normalized crops."""

from pathlib import Path
from time import perf_counter

import numpy as np

from platevision.cnn import perspective, vote
from platevision.model_manager import ModelManager
from platevision.runtime import Network


def main():
    """Report exact recoveries, regressions and secondary model usage."""
    a, b = [
        Network(f"local/cnn-v{i}/ocr.json", ModelManager(offline=True), "cpu", 2, 1)
        for i in (4, 3)
    ]
    for net in (a, b):
        net.load()
    for split in ("val", "test"):
        rows = []
        truth = []
        for f in sorted(Path("local/autoria/full").glob(split + "-*.npz")):
            with np.load(f) as d:
                rows.extend(d["images"].astype(np.float32)[:, None] / 255)
                truth.extend(
                    [[a.cfg["alphabet"].index(c) for c in s] for s in d["texts"]]
                )
        start = perf_counter()
        before = np.stack([p.argmax(1) for (p,) in perspective(a, rows)])
        mid = perf_counter()
        results = list(vote(a, b, rows))
        end = perf_counter()
        after = np.stack([p.argmax(1) for p, _ in results])
        old = (before == truth).all(1)
        new = (after == truth).all(1)
        print(
            split,
            len(rows),
            "before/after",
            old.sum(),
            new.sum(),
            "chars",
            (after == truth).sum(),
            "fixed",
            (new & ~old).sum(),
            "lost",
            (old & ~new).sum(),
            "retried",
            sum(q is not None for _, q in results),
            "ms",
            round(1000 * (mid - start) / len(rows), 3),
            round(1000 * (end - mid) / len(rows), 3),
        )


if __name__ == "__main__":
    main()
