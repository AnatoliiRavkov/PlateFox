"""Compare two UA formats on original hash-filtered OCR test crops."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from benchmarks.ua_originals import canonical
from examples.ua_auto import ua_reader
from training.autoria_sample import blocks, directory


def modern():
    hashes = set()
    for path in Path("local/autoria/full").glob("test-*.npz"):
        with np.load(path) as data:
            hashes.update(data["hashes"].tolist())
    if not hashes:
        raise FileNotFoundError("Missing modern test hashes")
    with directory() as archive:
        for _, pairs in blocks(archive, "test", 2453):
            for ann, raw in pairs:
                digest = hashlib.sha256(raw).hexdigest()
                if digest in hashes:
                    hashes.remove(digest)
                    yield raw, canonical(json.loads(ann)["description"].strip())
    if hashes:
        raise ValueError("Missing modern test samples")


if __name__ == "__main__":
    counts = Counter()
    with ua_reader() as model:
        for raw, label in modern():
            result = model.recognize_plate(raw)
            counts["tested"] += 1
            if result:
                counts["returned"] += 1
                counts["format"] += int(len(result.raw_text) == 8)
                counts["exact"] += int(canonical(result.text) == label)
    print("modern", dict(counts))
    from benchmarks.ua1995 import evaluate

    evaluate(auto=True)
