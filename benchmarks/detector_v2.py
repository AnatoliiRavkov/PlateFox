"""Compare two detectors on identical cached 512 frames and annotations."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from platevision import PlateRecognizer
from platevision.detector import iou


def measure(reader, paths, events=None):
    """One-to-one matching on images, with separate narrow box recall."""
    hits = total = preds = small = small_hits = 0
    elapsed = 0.0
    frames = 0
    seen = set()
    for path in paths:
        with np.load(path) as d:
            groups = np.split(d["quads"], np.cumsum(d["counts"])[:-1])
            for img, labels, key in zip(d["images"], groups, d["hashes"], strict=True):
                if key in seen:
                    continue
                seen.add(key)
                start = perf_counter()
                results = reader.detect(img)
                elapsed += perf_counter() - start
                frames += 1
                boxes = [np.r_[p.min(0), p.max(0)] for p in labels]
                total += len(boxes)
                small += sum(int(b[2] - b[0] < 48) for b in boxes)
                preds += len(results)
                for item in sorted(results, key=lambda p: -p.confidence):
                    scores = [iou(item.bbox, b) for b in boxes]
                    matched = bool(scores and max(scores) >= 0.5)
                    if events is not None:
                        events.append((item.confidence, matched))
                    if matched:
                        b = boxes.pop(int(np.argmax(scores)))
                        hits += 1
                        small_hits += int(b[2] - b[0] < 48)
    return {
        "frames": frames,
        "matches": hits,
        "labels": total,
        "predictions": preds,
        "small_hits": small_hits,
        "small": small,
        "ms": round(1000 * elapsed / max(frames, 1), 2),
    }


def main():
    """Use only local data. No new image downloads."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--adaptive-zoom", action="store_true")
    args = parser.parse_args()
    folder = "pilot" if args.pilot else "full"
    root = Path("local/detection-v2")
    for model in [Path("local/detection/full"), root / folder]:
        with PlateRecognizer(
            detector_manifest=model / "detector.json",
            adaptive_zoom=args.adaptive_zoom,
            offline=True,
            device="cpu",
            preprocessing="opencv",
            intra_op_num_threads=2,
        ) as reader:
            reader.detect(np.zeros((512, 512), np.uint8))
            for split in ("val", "test_wog"):
                paths = sorted(
                    root.glob(split + "-*.npz"),
                    key=lambda p: int(p.stem.split("-")[-1]),
                )
                if folder == "pilot":
                    paths = [
                        root / f"{split}-{k}.npz"
                        for k in (0, 135 if split == "val" else 8)
                    ]
                print(model, split, measure(reader, paths), flush=True)


if __name__ == "__main__":
    main()
