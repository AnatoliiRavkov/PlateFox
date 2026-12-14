"""Prepare real compact AUTO.RIA train crops without using validation images."""

import hashlib
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from benchmarks.ua_originals import canonical, dataset, records
from platevision.geometry import PlateRectifier
from platevision.recognizer import read_bgr
from platevision.types import Detection
from training.corner_data import directory, read_group

ROOT = Path("local/compact")
PATTERN = re.compile("[ABCEHIKMOPTX]{2}[0-9]{4}[ABCEHIKMOPTX]{2}")


def fetch(item, points_by_file):
    path = ROOT / f"{item.CRC}-{item.file_size}.npz"
    if path.exists():
        return
    with directory() as z:
        raw = next(read_group(z, [z.getinfo(item.filename)]))
    digest = hashlib.sha256(raw).hexdigest()
    frame = read_bgr(raw)
    crops = {}
    for j, points in enumerate(points_by_file[Path(item.filename).name]):
        q = np.array(points)
        box = tuple(map(int, (*q.min(0), *q.max(0))))
        det = Detection(box, 1.0, points)
        crop = PlateRectifier().crop(frame, det)
        crops[str(j)] = np.asarray(crop.resize((240, 160)))
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, digest=digest, **crops)
    tmp.replace(path)


def select():
    targets = {}
    blocked = {canonical(label) for _, _, label, _ in dataset(Path("local/ua"), False)}
    with directory() as z:
        for split in ("val", "test_wog"):
            for rec in records(z, split):
                for region in rec["regions"]:
                    text = region["region_attributes"].get("np")
                    if text:
                        blocked.add(canonical(text))
        labels = {}
        for rec in records(z, "train"):
            for region in rec["regions"]:
                attrs = region["region_attributes"]
                if attrs.get("region_name", "").replace("_", "-") not in (
                    "eu-ua-2004",
                    "eu-ua-2015",
                ):
                    continue
                text = canonical(attrs.get("np") or "")
                if not PATTERN.fullmatch(text) or text in blocked:
                    continue
                s = region["shape_attributes"]
                pts = list(zip(s["all_points_x"], s["all_points_y"]))
                if len(pts) != 4 or np.ptp(pts, axis=0).min() < 20:
                    continue
                w, h = np.ptp(pts, axis=0)
                if not 0.65 <= w / h <= 2.3:
                    continue
                name = rec["filename"]
                targets.setdefault(name, []).append(pts)
                labels.setdefault(name, []).append(text)
                blocked.add(text)
        items = [
            i
            for i in z.infolist()
            if i.filename.split("/")[1] == "train" and Path(i.filename).name in labels
        ]
    return items, labels, targets


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    items, labels, targets = select()
    print("eligible", len(items), flush=True)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda item: fetch(item, targets), items))
    print("cached", len(items))
