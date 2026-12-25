"""Fetch only the frames that are new in the AUTO.RIA Numberplate Dataset 2026-06-04.

The 13.8 GB archive is read by ranges (about 3.3 GB) and not stored: each new frame is kept as a
512x512 grayscale image with plate corners, as in training.detector_data. Frames already present in
the 2026-01-13 archive are skipped by checksum. Restarting continues after the last full block.
This archive has no license file, unlike the older one. Weights trained on it are for local use
until AUTO.RIA confirms the license.

python -m training.detector_new [--folder D:/platefox-detection] [--blocks N]
"""
import argparse
import hashlib
import json
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np

from training.corner_data import directory
from training.detector_data import convert
from training.peek_zip import Remote

NAME = "autoriaNumberplateDataset-2026-06-04"
URL = f"https://nomeroff.net.ua/datasets/{NAME}.zip"
BLOCK, SIDE, HOLDOUT = 16, 512, 10


def usable(record):
    """Plate regions must have four corners, otherwise a visible plate would count as background."""
    for region in record["regions"]:
        attrs, shape = region["region_attributes"], region["shape_attributes"]
        kind = str(attrs.get("class", attrs.get("label"))).strip()
        if kind == "numberplate":
            if len(shape.get("all_points_x", [])) != 4 or len(shape.get("all_points_y", [])) != 4:
                return False
            attrs["class"] = kind
    return True


def split_of(index):
    """Every tenth block is kept out of training for a final check."""
    return "new_val" if index % HOLDOUT == 5 else "new_train"


def fetch(folder, limit=None):
    folder.mkdir(parents=True, exist_ok=True)
    done = folder / "done.json"
    if done.exists():
        print("Новые фото уже готовы.")
        return
    cv2.setNumThreads(1)
    with directory() as old:
        known = {(i.CRC, i.file_size) for i in old.infolist()}
    remote = Remote(URL)
    with zipfile.ZipFile(remote) as archive:
        notes = folder / "labels.json"
        if not notes.exists():
            tmp = notes.with_suffix(".tmp")
            tmp.write_bytes(archive.read(f"{NAME}/train/via_region_data.json"))
            tmp.replace(notes)
        data = json.loads(notes.read_bytes())
        records = {r["filename"]: r for r in data.get("_via_img_metadata", data).values()}
        items = [i for i in archive.infolist() if i.filename.startswith(f"{NAME}/train/") and not i.is_dir()
                 and (i.CRC, i.file_size) not in known]
        items = sorted((i for i in items if Path(i.filename).name in records
                        and usable(records[Path(i.filename).name])), key=lambda i: i.header_offset)
        groups = [items[k:k + BLOCK] for k in range(0, len(items), BLOCK)]
        began, fresh = time.monotonic(), 0
        for n, group in enumerate(groups[:limit]):
            path = folder / f"{split_of(n)}-{n}.npz"
            if path.exists():
                continue
            images, hashes, quads, counts = [], [], [], []
            remote.prefetch([(i.header_offset, i.header_offset + i.compress_size + 1024) for i in group])
            for item in group:
                raw = archive.read(item)
                try:
                    image, points = convert(raw, records[Path(item.filename).name], SIDE)
                except (ValueError, cv2.error):
                    continue
                images.append(image)
                hashes.append(hashlib.sha256(raw).hexdigest())
                quads.extend(points)
                counts.append(len(points))
            if not images:
                continue
            tmp = folder / "new.tmp.npz"
            np.savez(tmp, images=images, hashes=hashes, quads=np.float32(quads).reshape(-1, 4, 2), counts=counts)
            tmp.replace(path)
            fresh += 1
            left = (time.monotonic() - began) / fresh * (len(groups) - n - 1) / 60
            print(f"\rновые фото: блок {n + 1}/{len(groups)}, осталось ~{left:.0f} мин   ", end="", flush=True)
    print()
    if limit is None:
        done.write_text(json.dumps({"url": URL, "frames": len(items)}), "utf8")
    print("Готово:", folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("local/detection-new"))
    parser.add_argument("--blocks", type=int, help="Blocks to fetch, for a quick check")
    args = parser.parse_args()
    fetch(args.folder, args.blocks)
