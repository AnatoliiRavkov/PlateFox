"""Evaluate low-light retry rules on detections cached by benchmarks.night_cache.

Select on validation only; WOG is replayed with the frozen rule.
"""
import argparse
import pickle
from collections import Counter
from itertools import product

import numpy as np

from platefox.detector import iou, nms
from platefox.types import Detection


def match(preds, boxes):
    boxes = list(boxes)
    hits = small = 0
    for bbox, _ in sorted(preds, key=lambda p: -p[1]):
        scores = [iou(bbox, b) for b in boxes]
        if scores and max(scores) >= .5:
            b = boxes.pop(int(np.argmax(scores)))
            hits += 1
            small += int(b[2] - b[0] < 48)
    return hits, small


def apply(rec, rule):
    """Return predictions after an optional retry for weak frames."""
    base = rec["profile"]
    if rule is None:
        return base, False
    variant, dark, weak_lo, accept = rule
    orig = rec["det"]["orig"]
    weak = (rec["mean"] < dark
            or any(weak_lo <= s < .4 for _, s in orig))
    if not weak or variant not in rec["det"]:
        return base, False
    extra = [(b, s) for b, s in rec["det"][variant] if s >= accept]
    merged = nms([Detection(b, s) for b, s in base + extra], .45)
    return [(d.bbox, d.confidence) for d in merged], True


def score(records, rule):
    t = Counter()
    for rec in records:
        preds, retried = apply(rec, rule)
        h, s = match(preds, rec["boxes"])
        t["hits"] += h
        t["small_hits"] += s
        t["preds"] += len(preds)
        t["labels"] += len(rec["boxes"])
        t["small"] += sum(int(b[2] - b[0] < 48) for b in rec["boxes"])
        t["retried"] += retried
        if not rec["boxes"]:
            t["neg_frames"] += 1
            t["neg_fp_frames"] += bool(preds)
            t["neg_fp"] += len(preds)
    t["fp"] = t["preds"] - t["hits"]
    t["f1"] = round(2 * t["hits"] / (t["labels"] + t["preds"]), 5)
    return dict(t)


def misses(records):
    """Break baseline misses down by brightness, width and best raw score."""
    rows = []
    for rec in records:
        boxes = list(rec["boxes"])
        for bbox, _ in sorted(rec["profile"], key=lambda p: -p[1]):
            s = [iou(bbox, b) for b in boxes]
            if s and max(s) >= .5:
                boxes.pop(int(np.argmax(s)))
        for b in boxes:
            best = max([s for d, s in rec["det"]["orig"] if iou(d, b) >= .5], default=0)
            found = sorted(k for k, v in rec["det"].items()
                           if any(s >= .4 and iou(d, b) >= .5 for d, s in v))
            rows.append((rec["mean"], b[2] - b[0], best, found))
    print("misses", len(rows))
    bright = Counter("dark<60" if m < 60 else "dim<100" if m < 100 else "day" for m, *_ in rows)
    width = Counter("<48" if w < 48 else "<96" if w < 96 else ">=96" for _, w, *_ in rows)
    raw = Counter("none" if s == 0 else "<.1" if s < .1 else "<.25" if s < .25 else "<.4"
                  for _, _, s, _ in rows)
    print(" brightness", dict(bright))
    print(" width", dict(width))
    print(" best raw score", dict(raw))
    print(" recoverable at .4 by", dict(Counter(k for *_, f in rows for k in f)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("val")
    parser.add_argument("test", nargs="?")
    args = parser.parse_args()
    with open(args.val, "rb") as f:
        val = pickle.load(f)
    allf = Counter("dark<60" if r["mean"] < 60 else "dim<100" if r["mean"] < 100 else "day"
                   for r in val)
    print("val frames by mean brightness", dict(allf))
    misses(val)
    names = sorted({k for r in val for k in r["det"]} - {"orig"})
    grid = [None, *product(names, (0, 60, 80, 100, 256), (.1, .2, .3, 1.0), (.4, .5, .6))]
    grid = [g for g in grid if g is None or g[1] > 0 or g[2] < 1]
    results = {g: score(val, g) for g in grid}
    base = results[None]
    print("val baseline", base)
    # Prefer F1 but forbid extra false-positive frames among negatives beyond one.
    allowed = [g for g in grid if results[g]["neg_fp_frames"] <= base["neg_fp_frames"] + 1]
    ranked = sorted(allowed, key=lambda g: -results[g]["f1"])[:8]
    for g in ranked:
        print("val", g, results[g])
    best = ranked[0]
    print("selected", best)
    if args.test:
        with open(args.test, "rb") as f:
            test = pickle.load(f)
        for g in dict.fromkeys([None, best]):
            print("test", g, score(test, g))


if __name__ == "__main__":
    main()
