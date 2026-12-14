"""Evaluate annotated UA plates on original AUTO.RIA validation photos."""

import hashlib
import json
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from benchmarks.ua_road import dataset
from platevision import PlateRecognizer
from platevision.detector import iou
from training.corner_data import ROOT, directory, read_group


def records(z, split):
    meta = next(
        i for i in z.infolist() if i.filename.endswith(f"/{split}/via_region_data.json")
    )
    raw = (ROOT / f"{split}.meta").read_bytes()
    if zlib.crc32(raw) != meta.CRC:
        raise ValueError("Invalid annotation CRC")
    obj = json.loads(raw)
    return obj.get("_via_img_metadata", obj).values()


def values(folder, key):
    paths = list(Path(folder).glob("train-*.npz"))
    if not paths:
        raise FileNotFoundError(folder)
    result = set()
    for path in paths:
        with np.load(path) as data:
            result.update(data[key].tolist())
    return result


def photo(item):
    path = ROOT / f"val-{item.CRC}-{item.file_size}.img"
    if path.exists():
        raw = path.read_bytes()
    else:
        with directory() as z:
            raw = next(read_group(z, [z.getinfo(item.filename)]))
        path.write_bytes(raw)
    if len(raw) != item.file_size or zlib.crc32(raw) != item.CRC:
        raise ValueError("Invalid photo CRC")
    return raw


def canonical(text):
    """Map Ukrainian plate glyphs to their Latin visual equivalents."""
    return text.upper().translate(str.maketrans("АВСЕНІКМОРТХ", "ABCEHIKMOPTX"))


def samples():
    blocked = values("local/autoria/full", "texts")
    hashes = values("local/detection-v2", "hashes")
    for _, _, label, raw in dataset(Path("local/ua"), False):
        blocked.add(label)
        hashes.add(hashlib.sha256(raw).hexdigest())
    targets = {}
    with directory() as z:
        for row in records(z, "train"):
            blocked.update(r["region_attributes"].get("np", "") for r in row["regions"])
        blocked = {canonical(s) for s in blocked if s}
        for row in records(z, "val"):
            for r in row["regions"]:
                attrs = r["region_attributes"]
                label = canonical(attrs.get("np", ""))
                if attrs.get("region_name") not in ("eu-ua-2004", "eu-ua-2015"):
                    continue
                if len(label) != 8 or label in blocked:
                    continue
                s = r["shape_attributes"]
                x, y = s["all_points_x"], s["all_points_y"]
                box = min(x), min(y), max(x), max(y)
                targets.setdefault(row["filename"], []).append((label, box))
        items = [
            i
            for i in z.infolist()
            if i.filename.split("/")[1] == "val" and Path(i.filename).name in targets
        ]
    print("eligible frames", len(items), flush=True)
    with ThreadPoolExecutor(4) as pool:
        for start in range(0, len(items), 12):
            batch = items[start : start + 12]
            for item, raw in zip(batch, pool.map(photo, batch), strict=True):
                digest = hashlib.sha256(raw).hexdigest()
                if digest in hashes:
                    continue
                hashes.add(digest)
                for label, box in targets[Path(item.filename).name]:
                    if label not in blocked:
                        blocked.add(label)
                        yield raw, label, box


def evaluate(rows, **options):
    counts = np.zeros((2, 3), dtype=int)
    with PlateRecognizer(
        **options,
        model_dir="local/road",
        offline=True,
        preprocessing="opencv",
        intra_op_num_threads=2,
    ) as reader:
        for raw, label, box in rows:
            for mode in (0, 1):
                reader.recover = bool(mode)
                hits = [p for p in reader.recognize(raw) if iou(box, p.bbox) >= 0.5]
                counts[mode] += [
                    1,
                    bool(hits),
                    any(canonical(p.text) == label for p in hits),
                ]
    print("targets, matched, exact", counts.tolist(), flush=True)


if __name__ == "__main__":
    rows = list(samples())
    if not rows:
        raise ValueError("No eligible photos")
    print("compact", sum((r - l) / (b - t) <= 2.3 for _, _, (l, t, r, b) in rows))
    evaluate(
        rows,
        detector_manifest="local/detection-v2/full/detector.json",
        ocr_manifest="local/cnn-v4/ocr-perspective.json",
        adaptive_zoom=True,
    )
    evaluate(rows, model="balanced")
    evaluate(
        rows,
        model="balanced",
        adaptive_zoom=True,
        detector_manifest="local/detection-v2/full/detector.json",
    )
