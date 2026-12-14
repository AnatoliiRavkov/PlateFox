"""Detection with and without low_light_retry on cached 512 frames.

python -m benchmarks.night_detect
Splits: val by mean brightness (day >= 100, dim < 100) and test_wog. Rule was
selected on val only (benchmarks.night_cache + benchmarks.night_eval).
"""
import gc
import json
import sys
from collections import Counter
from time import perf_counter

import cv2
import numpy as np

from benchmarks.night_cache import frames
from platefox import PlateRecognizer
from platefox.detector import iou


def rss_mb():
    try:
        import psutil
        return psutil.Process().memory_info().rss / 2**20
    except ImportError:
        return float("nan")


def run(profile, retry, data):
    with PlateRecognizer(model=profile, model_dir="local/hub-installed", offline=True,
                         device="cpu", intra_op_num_threads=2, low_light_retry=retry) as reader:
        reader.detect(np.zeros((512, 512, 3), np.uint8))
        gc.collect()
        before = rss_mb()
        out = {}
        for name, items in data.items():
            t, times = Counter(), []
            for im, boxes in items:
                start = perf_counter()
                preds = reader.detect(im)
                times.append(1000 * (perf_counter() - start))
                left = list(boxes)
                for d in sorted(preds, key=lambda p: -p.confidence):
                    s = [iou(d.bbox, b) for b in left]
                    if s and max(s) >= .5:
                        b = left.pop(int(np.argmax(s)))
                        t["hits"] += 1
                        t["small_hits"] += int(b[2] - b[0] < 48)
                t["labels"] += len(boxes)
                t["small"] += sum(int(b[2] - b[0] < 48) for b in boxes)
                t["preds"] += len(preds)
                if not boxes:
                    t["neg_frames"] += 1
                    t["neg_fp_frames"] += bool(preds)
                    t["neg_fp"] += len(preds)
            r = dict(t, frames=len(items))
            r["recall"] = round(r["hits"] / max(1, r["labels"]), 4)
            r["precision"] = round(r["hits"] / max(1, r["preds"]), 4)
            r["ms_median"] = round(float(np.median(times)), 2)
            r["ms_p95"] = round(float(np.percentile(times, 95)), 2)
            out[name] = r
        out["rss_mb_after_warmup"] = round(before, 1)
        out["rss_mb_end"] = round(rss_mb(), 1)
    return out


def main():
    data = {"val_day": [], "val_dim": [], "test_wog": []}
    for split in ("val", "test_wog"):
        for _, im, boxes in frames(split):
            name = split if split == "test_wog" else "val_dim" if im.mean() < 100 else "val_day"
            data[name].append((cv2.cvtColor(im, cv2.COLOR_GRAY2BGR), boxes))
    profiles = sys.argv[1:] or ["ua-balanced", "ua-accurate"]
    for profile in profiles:
        for retry in (False, True):
            print(json.dumps({"profile": profile, "low_light_retry": retry,
                              **run(profile, retry, data)}), flush=True)


if __name__ == "__main__":
    main()
