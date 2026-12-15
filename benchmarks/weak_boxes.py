"""Sub-threshold detector boxes accepted only on confident OCR.

cache: run a profile once on detection-v2 frames, store baseline results and
weak candidates (detector score in [low, threshold), no overlap with strong boxes).
sweep: offline recall/false boxes per OCR threshold on even/odd val hashes.
"""

import argparse
import pickle
from pathlib import Path
from time import perf_counter

import numpy as np

from platefox import PlateRecognizer
from platefox.detector import iou


def frames(split):
    seen = set()
    paths = sorted(Path("local/detection-v2").glob(split + "-*.npz"), key=lambda p: int(p.stem.split("-")[-1]))
    for path in paths:
        with np.load(path) as d:
            groups = np.split(d["quads"], np.cumsum(d["counts"])[:-1])
            for img, labels, key in zip(d["images"], groups, d["hashes"], strict=True):
                if key in seen:
                    continue
                seen.add(key)
                if img.ndim == 2:
                    img = np.repeat(img[:, :, None], 3, 2)
                yield str(key), img, [np.r_[p.min(0), p.max(0)] for p in labels]


def cache(profile, split, low, out):
    rows = []
    with PlateRecognizer(model=profile, model_dir="local/hub-installed", offline=True,
                         device="cpu", intra_op_num_threads=2) as reader:
        det = reader.detector
        high = det.threshold
        for key, img, boxes in frames(split):
            t = perf_counter()
            base = reader.recognize(img)
            base_ms = 1000 * (perf_counter() - t)
            det.threshold = low
            try:
                t = perf_counter()
                found = reader._detect([img])[0]
            finally:
                det.threshold = high
            strong = [d for d in found if d.confidence >= high] + [p for p in base]
            weak = [d for d in found if d.confidence < high
                    and all(iou(d.bbox, s.bbox) < .3 for s in strong)]
            read = reader._predict([img], [weak], t)[0] if weak else []
            extra_ms = 1000 * (perf_counter() - t)
            rows.append({"key": key, "labels": [b.tolist() for b in boxes],
                             "base": [(p.bbox, p.recognition_confidence) for p in base],
                             "weak": [(p.bbox, p.recognition_confidence, p.detection_confidence, p.text) for p in read],
                             "candidates": len(weak), "base_ms": base_ms, "extra_ms": extra_ms})
    Path(out).write_bytes(pickle.dumps(rows))
    print(len(rows), "frames ->", out)


def score(rows, threshold, det_low=0.0):
    hits = labels = preds = false = neg_frames = neg_false = 0
    for r in rows:
        boxes = [np.array(b) for b in r["labels"]]
        labels += len(boxes)
        items = [(b, c) for b, c in r["base"]]
        items += [(b, c) for b, c, d, _ in r["weak"] if c >= threshold and d >= det_low]
        preds += len(items)
        neg_frames += not boxes
        for b, _ in sorted(items, key=lambda x: -x[1]):
            s = [iou(b, x) for x in boxes]
            if s and max(s) >= .5:
                boxes.pop(int(np.argmax(s)))
                hits += 1
            else:
                false += 1
                neg_false += not r["labels"]
    return {"hits": hits, "labels": labels, "preds": preds, "false": false,
                "neg_frames": neg_frames, "neg_false": neg_false}


def sweep(path):
    rows = pickle.loads(Path(path).read_bytes())
    halves = {"even": rows[0::2], "odd": rows[1::2], "all": rows}
    print("candidates", sum(r["candidates"] for r in rows), "frames", len(rows),
          "base ms median/P95", *np.percentile([r["base_ms"] for r in rows], [50, 95]).round(1),
          "extra ms median/P95", *np.percentile([r["extra_ms"] for r in rows], [50, 95]).round(1))
    for t in (1.01, .99, .98, .97, .95, .93, .9):
        print(t, {k: score(v, t) for k, v in halves.items()})


def e2e(profile, split, value):
    """Real recognize() with weak_box_ocr=value; even/odd val halves, latency, false boxes."""
    rows = []
    with PlateRecognizer(model=profile, model_dir="local/hub-installed", offline=True, device="cpu",
                         intra_op_num_threads=2, weak_box_ocr=value) as reader:
        reader.recognize(np.zeros((512, 512, 3), np.uint8))
        for key, img, boxes in frames(split):
            t = perf_counter()
            out = reader.recognize(img)
            ms = 1000 * (perf_counter() - t)
            rows.append({"key": key, "labels": [b.tolist() for b in boxes], "weak": [],
                             "base": [(p.bbox, p.recognition_confidence) for p in out], "ms": ms})
    ms = [r["ms"] for r in rows]
    print(profile, split, value, "ms median/P95", *np.percentile(ms, [50, 95]).round(2),
          {k: score(v, 2) for k, v in {"even": rows[0::2], "odd": rows[1::2], "all": rows}.items()},
          flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["cache", "sweep", "e2e"])
    p.add_argument("--value", type=float, default=None)
    p.add_argument("--profile", default="ua-balanced")
    p.add_argument("--split", default="val")
    p.add_argument("--low", type=float, default=.15)
    p.add_argument("--out", default="local/weak-boxes.pkl")
    a = p.parse_args()
    if a.mode == "cache":
        cache(a.profile, a.split, a.low, a.out)
    elif a.mode == "sweep":
        sweep(a.out)
    else:
        e2e(a.profile, a.split, a.value)
