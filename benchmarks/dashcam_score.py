"""Score PlateFox on owner-labeled dashcam frames (local/dashcam-set).

python -m benchmarks.dashcam_score                 # dev: free to use for selection
python -m benchmarks.dashcam_score --split test    # held-out trips: only for a fixed configuration

Matching is one-to-one at IoU >= 0.3: hand-drawn boxes on 50-140 px plates are loose.
Prints counts only, never plate texts.
"""
import argparse
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from benchmarks.commons_ua import canonical
from platefox import PlateRecognizer
from platefox.detector import iou

ROOT = Path(os.environ.get("DASHCAM_SET", "local/dashcam-set"))
CONFIGS = {
    "balanced": {"model": "ua-balanced"},
    "balanced-weak": {"model": "ua-balanced", "weak_box_ocr": 0.95},
    "auto": {"model": "ua-auto"},
    "accurate": {"model": "ua-accurate"},
    "balanced-tile960": {"model": "ua-balanced", "tile_size": 960},
    "balanced-road720": {"model": "ua-balanced", "tile_size": 720, "tile_roi": (0, .28, 1, .94)},
    "dashcam": {"model": "ua-dashcam"},
    "v7-road-roi": {"detector_manifest": "local/hub-installed/ua-balanced/detector.json", "preprocessing": "opencv",
                    "ocr_manifest": "local/cnn-v7-road/ocr-perspective.json", "tile_size": 720,
                    "tile_roi": (0, .28, 1, .94), "recognition_threshold": .93},
    "balanced-tile640": {"model": "ua-balanced", "tile_size": 640},
}


def load(split):
    labels = json.loads((ROOT / "labels.json").read_text("utf8"))
    frames = json.loads((ROOT / "selection.json").read_text("utf8"))["frames"]
    return [(f, labels[f["file"]]) for f in frames if f["split"] == split and f["file"] in labels]


def match(boxes, gold):
    """Greedy one-to-one pairs (prediction index, label index), best overlap first."""
    pairs = sorted(((iou(b, g["bbox"]), i, j) for i, b in enumerate(boxes) for j, g in enumerate(gold)),
                   reverse=True)
    used_p, used_g, out = set(), set(), []
    for score, i, j in pairs:
        if score >= .3 and i not in used_p and j not in used_g:
            used_p.add(i)
            used_g.add(j)
            out.append((i, j))
    return out


def run(name, rows):
    totals, times = defaultdict(Counter), []
    with PlateRecognizer(model_dir="local/hub-installed", offline=True, device="cpu",
                         intra_op_num_threads=2, **CONFIGS[name]) as reader:
        reader.recognize(np.zeros((1080, 1920, 3), np.uint8))
        for f, lab in rows:
            img = cv2.imdecode(np.fromfile(ROOT / "images" / f["file"], np.uint8), cv2.IMREAD_COLOR)
            start = perf_counter()
            out = reader.recognize(img)
            times.append(1000 * (perf_counter() - start))
            found = reader.detect(img)
            gold = lab["plates"]
            c = Counter(frames=1, plates=len(gold), readable=sum(bool(g["text"]) for g in gold),
                        outputs=len(out), boxes=len(found))
            c["box_hit"] = sum(bool(gold[j]["text"]) for _, j in match([d.bbox for d in found], gold))
            pairs = match([p.bbox for p in out], gold)
            c["false_out"] = len(out) - len(pairs)
            for i, j in pairs:
                want = canonical(gold[j]["text"])
                c["on_unreadable" if not want else "exact" if canonical(out[i].text) == want else "wrong"] += 1
            for key in ("all", "night" if lab["night"] else "day", f["stratum"]):
                totals[key].update(c)
    print(f"{name}: ms median/P95 {np.median(times):.0f}/{np.percentile(times, 95):.0f}")
    for key, c in sorted(totals.items()):
        print(f"  {key:9} readable {c['readable']:3} box {c['box_hit']:3} exact {c['exact']:3} wrong {c['wrong']:2}"
              f" | on unreadable {c['on_unreadable']:2} false {c['false_out']:2} | raw boxes {c['boxes']}", flush=True)


def compare_ocr(manifests, split="dev"):
    """OCR alone on hand-drawn boxes: separates reading errors from missed plates."""
    from platefox.model_manager import ModelManager

    detector = ModelManager("local/hub-installed", True, False).install_profile("ua-balanced")["detector"]
    rows, lines = load(split), []
    for manifest in manifests:
        c = Counter()
        with PlateRecognizer(detector_manifest=detector, ocr_manifest=manifest, offline=True,
                             model_dir="local/hub-installed", device="cpu",
                             preprocessing="opencv", intra_op_num_threads=2) as reader:
            old = set("ABCEHIKMOPTX0123456789")
            for f, lab in rows:
                img = cv2.imdecode(np.fromfile(ROOT / "images" / f["file"], np.uint8), cv2.IMREAD_COLOR)
                for g in lab["plates"]:
                    want = canonical(g["text"])
                    if not want:
                        continue
                    x, y, r, b = g["bbox"]
                    out = reader.recognize_plate(img[y:b, x:r].copy())
                    kind = "none" if out is None else "exact" if canonical(out.text) == want else "wrong"
                    c[kind] += 1
                    c[("old" if set(want) <= old else "new"), kind] += 1
        lines.append(f"{Path(manifest).parent.name}: верно {c['exact']}/{c.total() // 2} "
                     f"(старые буквы {c['old', 'exact']}, с новыми {c['new', 'exact']}), "
                     f"ошибочно {c['wrong']}, нет ответа {c['none']}")
    return lines


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("configs", nargs="*", default=list(CONFIGS))
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    args = parser.parse_args()
    rows = load(args.split)
    print(args.split, "frames", len(rows))
    for config in args.configs:
        run(config, rows)
