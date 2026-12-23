"""Find red plates in the AUTO.RIA Numberplate Dataset (CC BY 4.0, ARS Online OU).

python -m training.find_red_plates

Streams the archive (10.6 GB) in memory and keeps only photos with a labeled red plate in
local/red-plates (or RED_PLATES_DIR). Restarting continues after the last finished part. Stops if the disk is nearly full.
"""
import json
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from benchmarks.ua_originals import records
from training.corner_data import directory, read_group

OUT = Path(os.environ.get("RED_PLATES_DIR", "local/red-plates"))
PART = 24_000_000
SPARE = 400_000_000   # bytes that must stay free on the disk


def red_share(im, xs, ys):
    """Share of red pixels inside the labeled polygon, same rule as platefox.preprocessing.red_plate."""
    x, y = max(0, min(xs)), max(0, min(ys))
    part = im[y:max(ys) + 1, x:max(xs) + 1]
    if part.shape[0] < 6 or part.shape[1] < 16:
        return 0.
    mask = np.zeros(part.shape[:2], np.uint8)
    cv2.fillPoly(mask, [np.array([(a - x, b - y) for a, b in zip(xs, ys)], np.int32)], 1)
    a = part.astype(np.int16)
    red, other = a[:, :, 2], np.maximum(a[:, :, 0], a[:, :, 1])
    good = (red - other > 30) & (red - other > .25 * red)
    return float(good[mask > 0].mean()) if mask.any() else 0.


def scan(task):
    items, regions = task
    with directory() as z:
        found, broken = [], 0
        for item, raw in zip(items, read_group(z, items), strict=True):
            im = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if im is None:
                broken += 1
                continue
            for xs, ys, attrs in regions[item.filename]:
                share = red_share(im, xs, ys)
                if share >= .4:
                    found.append({"file": item.filename, "crc": item.CRC, "x": xs, "y": ys,
                                  "share": round(share, 2), "attrs": attrs})
                    (OUT / f"{item.CRC}.jpg").write_bytes(raw)
    return items[0].filename, found, len(items), broken


def main():
    cv2.setNumThreads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    regions = {}
    with directory() as z:
        labels = {}
        for split in ("train", "val"):
            for row in records(z, split):
                boxes = []
                for r in row["regions"]:
                    s = r["shape_attributes"]
                    if "all_points_x" in s:
                        boxes.append((s["all_points_x"], s["all_points_y"], r["region_attributes"]))
                labels[split, row["filename"]] = boxes
        order = sorted((i for i in z.infolist() if not i.is_dir()), key=lambda i: i.header_offset)
    parts, current, size, last = [], [], 0, None
    for i in order:
        boxes = labels.get((i.filename.split("/")[1], i.filename.rsplit("/", 1)[-1]))
        if not boxes or i.filename.endswith(".json"):
            continue
        # Members far apart go to different parts: a part is one contiguous download.
        if current and (size + i.compress_size > PART or i.header_offset - last > 2_000_000):
            parts.append(current)
            current, size = [], 0
        regions[i.filename] = boxes
        current.append(i)
        size += i.compress_size
        last = i.header_offset + i.compress_size
    parts.append(current)
    done_path, done = OUT / "done.jsonl", {}
    if done_path.exists():
        done = {r["part"]: r for r in map(json.loads, done_path.read_text("utf8").splitlines())}
    todo = [p for p in parts if p[0].filename not in done]
    print(f"photos {sum(map(len, parts))}, parts {len(parts)}, left {len(todo)}", flush=True)
    start, hits = time.time(), sum(len(r["found"]) for r in done.values())
    with ThreadPoolExecutor(3) as pool, done_path.open("a", encoding="utf8") as log:
        for k in range(0, len(todo), 6):
            if shutil.disk_usage(OUT).free < SPARE:
                raise SystemExit("Disk is nearly full: free some space and run again")
            for part, found, n, broken in pool.map(scan, [(p, regions) for p in todo[k:k + 6]]):
                hits += len(found)
                log.write(json.dumps({"part": part, "found": found, "photos": n, "broken": broken}, ensure_ascii=False) + "\n")
                log.flush()
            ready = min(k + 6, len(todo))
            left = (time.time() - start) / ready * (len(todo) - ready) / 60
            print(f"{ready}/{len(todo)} parts, red plates {hits}, ~{left:.0f} min left", flush=True)
    print("DONE")


if __name__ == "__main__":
    main()
