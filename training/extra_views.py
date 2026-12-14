"""Recover additional train-only views from the pinned local AUTO.RIA ZIP ranges."""

import hashlib
import io
import json
from collections import Counter

import cv2
import numpy as np
from PIL import Image

from platevision.standard import sequence_tensor
from training.autoria_sample import ROOT, blocks, directory


def prepare(pilot=False):
    """Keep up to two extra distinct images per existing train label."""
    cv2.setNumThreads(1)
    target = ROOT / "views"
    target.mkdir(exist_ok=True)
    cached = [
        target / f"views-{i}.npz" for i in range(0, 512 if pilot else 123266, 512)
    ]
    if all(path.exists() for path in cached):
        return cached
    allowed = set()
    hashes = set()
    pixels = set()
    counts = Counter()
    for file in sorted((ROOT / "full").glob("*.npz")):
        if not file.name.startswith(("train-", "test-", "val-")):
            continue
        with np.load(file) as d:
            if file.name.startswith("train-"):
                allowed.update(d["texts"].tolist())
            hashes.update(d["hashes"].tolist())
            pixels.update(hashlib.sha256(x).digest() for x in d["images"])
    if len(allowed) != 39994:
        raise ValueError("Expected the original 39994-label cache")
    files = []
    with directory() as archive:
        for first, pairs in blocks(archive, "train", 512 if pilot else 123266):
            path = target / f"views-{first}.npz"
            files.append(path)
            if path.exists():
                with np.load(path) as d:
                    counts.update(d["texts"].tolist())
                    hashes.update(d["hashes"].tolist())
                    pixels.update(hashlib.sha256(x).digest() for x in d["images"])
                continue
            imgs, labels, keys = [], [], []
            for annotation, raw in pairs:
                text = json.loads(annotation)["description"].strip().upper()
                if text not in allowed or counts[text] >= 2:
                    continue
                digest = hashlib.sha256(raw).hexdigest()
                if digest in hashes:
                    continue
                with Image.open(io.BytesIO(raw)) as im:
                    x = sequence_tensor(im.convert("RGB"))
                if x is None:
                    continue
                image = np.rint(255 * x[0]).astype(np.uint8)
                fingerprint = hashlib.sha256(image).digest()
                if fingerprint in pixels:
                    continue
                pixels.add(fingerprint)
                hashes.add(digest)
                counts[text] += 1
                imgs.append(image)
                keys.append(digest)
                labels.append(text)
            tmp = path.with_suffix(".tmp.npz")
            np.savez(
                tmp, images=np.asarray(imgs, dtype=np.uint8), texts=labels, hashes=keys
            )
            tmp.replace(path)
            if first % 5120 == 0:
                print("Scanned", first, "added", sum(counts.values()), flush=True)
    print("Extra views", sum(counts.values()), "labels", len(counts), flush=True)
    return files


if __name__ == "__main__":
    prepare()
