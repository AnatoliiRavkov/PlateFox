"""Two-row UA-1995 plates: python -m benchmarks.square1995 MANIFEST [MANIFEST ...]

python -m benchmarks.square1995 --frames PROFILE [photos cam line compact]
compares whole frames with and without the two-row reader inside an installed profile.

Data from training.square1995_data. "photos" are plates cut by the library detector from whole
AUTO.RIA photos (libcrops.pkl); "new" ones do not occur in OCR training. Prints counts only.
"""
import json
import pickle
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from platefox import PlateRecognizer
from platefox.detector import iou
from platefox.model_manager import ModelManager
from platefox.runtime import Network
from platefox.square import read_square
from training.train_square1995 import foreign, tractors

FOLDER = Path("D:/platefox-square1995")


def main():
    data = np.load(FOLDER / "gray.npz")
    crops = pickle.loads((FOLDER / "libcrops.pkl").read_bytes())
    sets = {s: ([Image.fromarray(g) for g in data[s + "_x"]], data[s + "_y"].tolist()) for s in ("val", "test")}
    for name, flag in (("photos new", False), ("photos seen", True)):
        part = [c for c in crops if c[2] == flag]
        sets[name] = [Image.fromarray(c[0]) for c in part], [c[1] for c in part]
    field = tractors()
    for split in ("val", "test"):
        sets["tractor " + split] = [Image.fromarray(g) for g in field[split][0]], field[split][1]
    images, kinds = foreign("test")
    strange = [Image.fromarray(g) for g in images]
    for path in sys.argv[1:]:
        net = Network(Path(path), ModelManager(offline=True), "cpu", 2, 1)
        for sure in (.7, .85):
            line = []
            for name, (images, labels) in sets.items():
                out = [p[0] for p in read_square(net, images, sure)]
                right = sum(a == b for a, b in zip(out, labels, strict=True))
                line.append(f"{name} {right}/{sum(map(bool, out)) - right} of {len(labels)}")
            hits = Counter(k for k, p in zip(kinds, read_square(net, strange, sure), strict=True) if p[0])
            print(path, sure, "right/wrong:", "; ".join(line), "; others", sum(hits.values()), "of", len(kinds), dict(hits), flush=True)


def whole(name):
    """Frames with (text, box) labels; box is None when the photo shows one plate."""
    from benchmarks.detector_swap import dashcam, photos

    if name == "photos":
        rows = {}
        for file, text, box, _, seen, kind in json.loads((FOLDER / "photos" / "info.json").read_text()):
            if not seen and kind != "eu":
                rows.setdefault(file, []).append((text, box))
        for file, gold in rows.items():
            yield str(FOLDER / "photos" / file), gold
    else:
        for _, image, gold in dashcam() if name == "cam" else photos(name):
            yield image, gold


def frames(profile, names):
    from benchmarks.commons_ua import canonical

    with PlateRecognizer(model=profile, model_dir="local/hub-installed", offline=True, device="cpu",
                         intra_op_num_threads=2) as reader:
        network = reader.square_net
        for name in names or ("photos", "cam", "line", "compact"):
            counts, times = {"without": Counter(), "with": Counter()}, {"without": [], "with": []}
            for image, gold in whole(name):
                for who, c in counts.items():
                    reader.square_net = network if who == "with" else None
                    start = perf_counter()
                    out = reader.recognize(image)
                    times[who].append(1000 * (perf_counter() - start))
                    c["plates"] += sum(bool(canonical(t)) for t, _ in gold)
                    c["answers"] += len(out)
                    for text, box in gold:
                        near = [p for p in out if box is None or iou(box, p.bbox) >= .5]
                        if near and canonical(text):
                            c["exact" if any(canonical(p.text) == canonical(text) for p in near) else "wrong"] += 1
            for who, c in counts.items():
                print(profile, name, who, dict(sorted(c.items())), "ms", np.percentile(times[who], [50, 95]).round(1).tolist(), flush=True)
        reader.square_net = network


if __name__ == "__main__":
    if sys.argv[1:2] == ["--frames"]:
        frames(sys.argv[2], sys.argv[3:])
    else:
        main()
