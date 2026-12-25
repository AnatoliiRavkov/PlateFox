"""Compare two detectors inside a Hub profile on local whole frames, frame by frame.

python -m benchmarks.detector_swap cam ua-balanced NEW/detector.json      # dashcam sets
python -m benchmarks.detector_swap line ua-balanced NEW/detector.json     # one-line UA photos
python -m benchmarks.detector_swap compact ua-accurate NEW/detector.json  # compact UA plates
python -m benchmarks.detector_swap wog ua-balanced NEW/detector.json      # boxes only

"old" is local/detection-v2/full. Prints counts and times only, never plate texts.
"""
import argparse
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from benchmarks.commons_ua import canonical
from benchmarks.dashcam_score import match
from benchmarks.detector_v2 import measure
from platefox import PlateRecognizer
from platefox.detector import iou

OLD = Path("local/detection-v2/full/detector.json")


def readers(profile, new):
    """Two readers that differ only in the detector network."""
    options = {"offline": True, "device": "cpu", "intra_op_num_threads": 2}
    out = {}
    for who, manifest in (("old", OLD), ("new", new)):
        out[who] = PlateRecognizer(model=profile, model_dir="local/hub-installed", **options)
        out[who].detector.net = PlateRecognizer(detector_manifest=manifest.resolve(), **options).detector.net
        out[who].recognize(np.zeros((720, 1280, 3), np.uint8))
    return out


def dashcam():
    """Frames of the tuning trips and of the later trips. The held-out test split is not read."""
    for root in (Path("local/dashcam-set"), Path("local/dashcam-fresh")):
        labels = json.loads((root / "labels.json").read_text("utf8"))
        frames = json.loads((root / "selection.json").read_text("utf8"))["frames"]
        for f in frames:
            if f["file"] in labels and (root.name == "dashcam-fresh" or f["split"] == "dev"):
                image = cv2.imdecode(np.fromfile(root / "images" / f["file"], np.uint8), 1)
                yield root.name, image, [(g["text"], g["bbox"]) for g in labels[f["file"]]["plates"]]


def photos(task):
    if task == "line":
        from benchmarks.ua_road import dataset
        for _, _, label, raw in dataset(Path("local/ua"), False):
            yield task, raw, [(label, None)]
    else:
        from benchmarks.ua_originals import samples
        for raw, label, box in samples():
            yield task, raw, [(label, box)]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("task", choices=["cam", "line", "compact", "wog"])
    parser.add_argument("profile")
    parser.add_argument("new", type=Path)
    args = parser.parse_args()
    pair = readers(args.profile, args.new)
    if args.task == "wog":
        files = sorted(Path("local/detection-v2").glob("test_wog-*.npz"))
        for who, reader in pair.items():
            print(who, measure(reader, files), flush=True)
        return
    counts, times = {}, {who: [] for who in pair}
    for name, image, gold in dashcam() if args.task == "cam" else photos(args.task):
        good = {}
        for who, reader in pair.items():
            start = perf_counter()
            out = reader.recognize(image)
            times[who].append(1000 * (perf_counter() - start))
            c = counts.setdefault((name, who), Counter())
            good[who] = set()
            if args.task == "cam":
                pairs = match([p.bbox for p in out], [{"bbox": box} for _, box in gold])
            else:
                pairs = [(i, 0) for i, p in enumerate(out) if gold[0][1] is None or iou(gold[0][1], p.bbox) >= .5]
            for i, j in pairs:
                want = canonical(gold[j][0])
                kind = "unreadable" if not want else "exact" if canonical(out[i].text) == want else "wrong"
                c[kind] += 1
                if kind == "exact":
                    good[who].add(j)
            c.update(plates=sum(bool(t) for t, _ in gold), outputs=len(out))
        flips = counts.setdefault((name, "changed"), Counter())
        flips.update(gained=len(good["new"] - good["old"]), lost=len(good["old"] - good["new"]))
    for key, c in sorted(counts.items()):
        print(*key, dict(sorted(c.items())))
    for who, t in times.items():
        print(who, "ms median/P95", np.percentile(t, [50, 95]).round(1).tolist())


if __name__ == "__main__":
    main()
