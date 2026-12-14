"""Full-frame detector cache, distinct from the tightly cropped corner data."""

import hashlib
import json
import zlib
from pathlib import Path

import cv2
import numpy as np

from platevision.geometry import order
from training.corner_data import ROOT, directory, read_group

CACHE = Path("local/detection")
SIZE = 320


def convert(raw, record, size=SIZE):
    """Map all four-point numberplate polygons to a letterboxed grayscale image."""
    im = cv2.imdecode(
        np.frombuffer(raw, np.uint8),
        cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION,
    )
    if im is None:
        raise ValueError("Unreadable image")
    h, w = im.shape
    scale = size / max(w, h)
    a, b = max(1, round(w * scale)), max(1, round(h * scale))
    x, y = (size - a) // 2, (size - b) // 2
    canvas = np.full((size, size), 114, np.uint8)
    canvas[y : y + b, x : x + a] = cv2.resize(
        im, (a, b), interpolation=cv2.INTER_LINEAR
    )
    points = []
    for r in record["regions"]:
        attrs = r["region_attributes"]
        if attrs.get("class", attrs.get("label")) != "numberplate":
            continue
        s = r["shape_attributes"]
        if len(s.get("all_points_x", [])) != 4 or len(s.get("all_points_y", [])) != 4:
            continue
        try:
            q = order(np.column_stack((s["all_points_x"], s["all_points_y"])))
        except ValueError:
            continue
        q = np.clip(q * [a / w, b / h] + [x, y], 0, size - 1)
        if np.ptp(q, axis=0).min() >= 3:
            points.append(q)
    return canvas, np.asarray(points, np.float32).reshape(-1, 4, 2)


def prepare(pilot=False, *, size=SIZE, cache=CACHE):
    """Store numeric, fixed-size blocks and reuse completed downloads."""
    cache.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    paths = {}
    with directory() as z:
        for split in ("test_wog", "val", "train"):
            meta = next(
                i
                for i in z.infolist()
                if i.filename.endswith("/" + split + "/via_region_data.json")
            )
            path = ROOT / (split + ".meta")
            if not path.exists():
                path.write_bytes(next(read_group(z, [meta])))
            payload = path.read_bytes()
            if zlib.crc32(payload) != meta.CRC:
                raise ValueError("Annotation CRC mismatch")
            data = json.loads(payload)
            records = {
                r["filename"]: r for r in data.get("_via_img_metadata", data).values()
            }
            groups = []
            for item in z.infolist():
                if (
                    item.filename.split("/")[1] != split
                    or Path(item.filename).name not in records
                ):
                    continue
                if (
                    not groups
                    or len(groups[-1]) >= 16
                    or item.header_offset - groups[-1][0].header_offset > 16000000
                ):
                    groups.append([])
                groups[-1].append(item)
            indices = range(len(groups))
            if pilot:
                indices = np.linspace(
                    0, len(groups) - 2, 6 if split == "train" else 2, dtype=int
                )
            paths[split] = []
            for j, k in enumerate(indices):
                out = cache / f"{split}-{k}.npz"
                paths[split].append(out)
                if out.is_file():
                    continue
                images, hashes, quads, counts = [], [], [], []
                for item, raw in zip(groups[k], read_group(z, groups[k]), strict=True):
                    im, q = convert(raw, records[Path(item.filename).name], size)
                    images.append(im)
                    hashes.append(hashlib.sha256(raw).hexdigest())
                    quads.extend(q)
                    counts.append(len(q))
                tmp = out.with_suffix(".tmp.npz")
                np.savez(
                    tmp,
                    images=images,
                    hashes=hashes,
                    quads=np.float32(quads).reshape(-1, 4, 2),
                    counts=counts,
                )
                tmp.replace(out)
                print(split, j + 1, len(indices), "plates", len(quads), flush=True)
    return paths


if __name__ == "__main__":
    prepare(True)
