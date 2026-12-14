"""Stream selected AUTO.RIA detector examples from a pinned ZIP64 directory."""

import copy
import hashlib
import io
import json
import time
import urllib.request
import zipfile
from http.client import IncompleteRead
from pathlib import Path

URL = "https://nomeroff.net.ua/datasets/autoriaNumberplateDataset-2026-01-13.zip"
SIZE = 10622649123
START = 10619846644
PIN = "d62d529fda1111717427d7af8fefbab0d785d754faac8ea71744e064b4447b97"
ROOT = Path("local/corners")


def fetch(start, end):
    """Retry interrupted transfers without repeating completed blocks."""
    for attempt in range(4):
        try:
            return _fetch(start, end)
        except (OSError, IncompleteRead):
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def _fetch(start, end):
    """Require exact HTTP byte ranges."""
    req = urllib.request.Request(URL, headers={"Range": f"bytes={start}-{end - 1}"})
    with urllib.request.urlopen(req, timeout=90) as response:
        if response.headers.get("Content-Range") != f"bytes {start}-{end - 1}/{SIZE}":
            raise ValueError("Wrong range")
        data = response.read(end - start)
        if len(data) != end - start:
            raise OSError("Incomplete download")
        return data


def directory():
    """Verify the full archive directory hash."""
    ROOT.mkdir(exist_ok=True, parents=True)
    path = ROOT.parent / "corner.idx"
    b = path.read_bytes() if path.exists() else fetch(START, SIZE)
    if hashlib.sha256(b).hexdigest() != PIN:
        raise ValueError("Directory changed")
    if not path.exists():
        path.write_bytes(b)
    return zipfile.ZipFile(io.BytesIO(b))


def read_group(z, items):
    """Unpack a contiguous group in memory, checking each CRC."""
    start = items[0].header_offset
    end = items[-1].header_offset + items[-1].compress_size + 1024
    z.fp = io.BytesIO(fetch(START + start, min(SIZE, START + end)))
    for item in items:
        entry = copy.copy(item)
        entry.header_offset -= start
        entry._end_offset = None
        yield z.read(entry)


def prepare(pilot=False):
    """Cache only labeled plate crops. Distribute the pilot across archive order."""
    import cv2
    import numpy as np

    from platevision.geometry import order

    cv2.setNumThreads(1)
    files = {}
    with directory() as z:
        for split in ("val", "test_wog", "train"):
            meta = next(
                i
                for i in z.infolist()
                if i.filename.endswith("/" + split + "/via_region_data.json")
            )
            path = ROOT / (split + ".meta")
            if not path.exists():
                path.write_bytes(next(read_group(z, [meta])))
            import zlib

            if zlib.crc32(path.read_bytes()) != meta.CRC:
                raise ValueError("Annotation checksum mismatch")
            obj = json.loads(path.read_bytes())
            records = {
                a["filename"]: a for a in obj.get("_via_img_metadata", obj).values()
            }
            entries = [
                i
                for i in z.infolist()
                if i.filename.split("/")[1] == split
                and Path(i.filename).name in records
            ]
            blocks = []
            for item in entries:
                if (
                    not blocks
                    or len(blocks[-1]) >= 32
                    or item.header_offset - blocks[-1][0].header_offset > 24000000
                ):
                    blocks.append([])
                blocks[-1].append(item)
            if pilot:
                indices = np.linspace(
                    0, len(blocks) - 1, 10 if split == "train" else 3, dtype=int
                )
            else:
                indices = range(len(blocks))
            files[split] = []
            for j, k in enumerate(indices):
                out = ROOT / f"{split}-{k}.npz"
                files[split].append(out)
                if out.exists():
                    continue
                images, targets, hashes = [], [], []
                entries_group = blocks[k]
                for item, raw in zip(
                    entries_group, read_group(z, entries_group), strict=True
                ):
                    image = None
                    for region in records[Path(item.filename).name]["regions"]:
                        attrs = region["region_attributes"]
                        shape = region["shape_attributes"]
                        if (
                            attrs.get("class", attrs.get("label")) != "numberplate"
                            or len(shape.get("all_points_x", [])) != 4
                        ):
                            continue
                        if image is None:
                            image = cv2.imdecode(
                                np.frombuffer(raw, np.uint8),
                                cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION,
                            )
                            if image is None:
                                raise ValueError("Unreadable image")
                        try:
                            pts = order(
                                np.column_stack(
                                    (shape["all_points_x"], shape["all_points_y"])
                                )
                            )
                        except ValueError:
                            continue
                        x, y, w, h = cv2.boundingRect(pts)
                        if (
                            min(w, h) < 12
                            or x < 0
                            or y < 0
                            or x + w > image.shape[1]
                            or y + h > image.shape[0]
                        ):
                            continue
                        images.append(
                            cv2.resize(
                                image[y : y + h, x : x + w],
                                (96, 48),
                                interpolation=cv2.INTER_AREA,
                            )
                        )
                        targets.append((pts - [x, y]) / [w, h])
                        hashes.append(hashlib.sha256(raw).hexdigest())
                tmp = out.with_suffix(".part.npz")
                np.savez(tmp, x=images, y=targets, sha=hashes)
                tmp.replace(out)
                print(split, j + 1, len(indices), len(images), flush=True)
    return files
