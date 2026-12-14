"""Evaluate frozen PlateFox OCR on the AUTO.RIA UA-1995 test split."""

import copy
import hashlib
import io
import json
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

URL = "https://nomeroff.net.ua/datasets/autoriaNumberplateOcrUa-1995-2023-02-06.zip"
START = 2879605432
SIZE = 2895492984
PIN = "38e5d23f8d615900f50650a3ff89e8ef898fe4af99f92a2b88e3f9e31b2b0294"
ROOT = Path("local/ua1995")


def block(start, end):
    """Cache bounded HTTP ranges under the ignored project directory."""
    ROOT.mkdir(parents=True, exist_ok=True)
    path = ROOT / f"{start}-{end}.bin"
    if path.exists() and path.stat().st_size == end - start:
        return path.read_bytes()
    req = Request(URL, headers={"Range": f"bytes={start}-{end - 1}"})
    with urlopen(req, timeout=120) as response:
        if response.headers.get("Content-Range") != f"bytes {start}-{end - 1}/{SIZE}":
            raise ValueError("Unexpected byte range")
        raw = response.read(end - start)
    if len(raw) != end - start:
        raise ValueError("Short read")
    temp = path.with_suffix(".part")
    temp.write_bytes(raw)
    temp.replace(path)
    return raw


def groups(split="test", chunk=64):
    data = block(START, SIZE)
    if hashlib.sha256(data).hexdigest() != PIN:
        raise ValueError("Archive changed")
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for kind in ("ann", "img"):
            items = sorted(
                (
                    i
                    for i in z.infolist()
                    if f"/{split}/{kind}/" in i.filename and i.file_size
                ),
                key=lambda i: i.header_offset,
            )
            for index in range(0, len(items), chunk):
                yield items[index : index + chunk]


def bounds(items):
    return START + items[0].header_offset, START + items[-1].header_offset + items[
        -1
    ].compress_size + 1024


def download():
    with ThreadPoolExecutor(5) as pool:
        for _ in pool.map(lambda items: len(block(*bounds(items))), groups()):
            pass


def unpack(z, items):
    start = items[0].header_offset
    z.fp = io.BytesIO(block(*bounds(items)))
    for item in items:
        entry = copy.copy(item)
        entry.header_offset -= start
        entry._end_offset = None
        yield Path(item.filename).stem, z.read(entry)


def evaluate(ctc=False, manifest=None, auto=False):
    from collections import Counter

    from benchmarks.ua_originals import canonical, directory, records, values
    from examples.compact_local import local_reader
    from examples.ua_auto import ua_reader as auto_reader
    from platefox import PlateRecognizer

    blocked = {canonical(t) for t in values("local/autoria/full", "texts")}
    hashes = values("local/autoria/full", "hashes")
    with directory() as z:
        for split in ("train", "val"):
            for row in records(z, split):
                blocked.update(
                    canonical(r["region_attributes"].get("np") or "")
                    for r in row["regions"]
                )
    labels = {}
    counts = Counter()
    lengths = Counter()
    with (
        zipfile.ZipFile(io.BytesIO(block(START, SIZE))) as z,
        (
            auto_reader()
            if auto
            else PlateRecognizer(
                device="cpu",
                offline=True,
                intra_op_num_threads=2,
                detector_manifest="local/detection-v2/full/detector.json",
                ocr_manifest=manifest or "local/ctc-full/ocr.json",
            )
            if ctc or manifest
            else local_reader(True, True)
        ) as reader,
    ):
        for items in groups():
            for key, raw in unpack(z, items):
                if "/ann/" in items[0].filename:
                    if key in labels:
                        raise ValueError("Duplicate annotation")
                    labels[key] = canonical(json.loads(raw)["description"].strip())
                    continue
                label = labels.pop(key)
                digest = hashlib.sha256(raw).hexdigest()
                counts["images"] += 1
                if not label or label in blocked or digest in hashes:
                    counts["excluded"] += 1
                    continue
                blocked.add(label)
                hashes.add(digest)
                lengths[len(label)] += 1
                counts["tested"] += 1
                result = reader.recognize_plate(raw)
                if result:
                    counts["returned"] += 1
                    counts["format"] += int(len(result.raw_text) == 7)
                    counts["exact"] += int(canonical(result.text) == label)
    if labels:
        raise ValueError("Missing test images")
    print(dict(counts), dict(lengths))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    models = parser.add_mutually_exclusive_group()
    models.add_argument("--ctc", action="store_true")
    models.add_argument("--manifest")
    args = parser.parse_args()
    download()
    evaluate(args.ctc, args.manifest)
