"""Account for the training split without opening road images."""

import json
import re
from collections import Counter

import numpy as np

from training.autoria_sample import ROOT, blocks, directory


def main():
    """Count distinct standard labels, duplicates and retained split overlaps."""
    labels = Counter()
    formats = Counter()
    with directory() as archive:
        for _, pairs in blocks(archive, "train", 123266, annotations_only=True):
            for ann, _ in pairs:
                s = json.loads(ann)["description"].upper().strip()
                if re.fullmatch("[ABCEHIKMOPTX]{2}[0-9]{4}[ABCEHIKMOPTX]{2}", s):
                    labels[s] += 1
                else:
                    formats[
                        "".join(
                            "D" if c.isdigit() else "L" if c.isalpha() else "-"
                            for c in s
                        )
                    ] += 1
    retained = {}
    for split in ("train", "val", "test"):
        retained[split] = set()
        for file in (ROOT / "full").glob(split + "-*.npz"):
            with np.load(file) as d:
                retained[split].update(d["texts"].tolist())
    reserved = retained["test"] | retained["val"]
    print(
        "other",
        sum(formats.values()),
        formats.most_common(4),
        "standard",
        sum(labels.values()),
        "distinct",
        len(labels),
        "reserved",
        len(labels.keys() & reserved),
        "not retained",
        len(labels.keys() - reserved - retained["train"]),
        "retained",
        len(retained["train"]),
    )
    print(
        "additional views before filtering",
        sum(labels[t] - 1 for t in retained["train"]),
    )


if __name__ == "__main__":
    main()
