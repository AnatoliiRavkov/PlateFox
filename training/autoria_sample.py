"""Range cache for AUTO.RIA Numberplate OCR UA, ARS Online OU, CC BY 4.0."""

import hashlib
import io
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path("local/autoria")
URL = "https://nomeroff.net.ua/datasets/autoriaNumberplateOcrUa-2025-01-10.zip"
START = 8099178210
SIZE = 8138161484
PIN = "ba65ef5440ae89a41aabd70b07f195715923f71b14bd843c26eb2bb96bad285a"


def fetch(start, end):
    """Resume at range boundaries and reject unexpected responses."""
    path = ROOT / f"{start}-{end}.bin"
    if path.exists() and path.stat().st_size == end - start:
        return path.read_bytes()
    req = urllib.request.Request(URL, headers={"Range": f"bytes={start}-{end - 1}"})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=100) as r:
                if r.headers.get("Content-Range") != f"bytes {start}-{end - 1}/{SIZE}":
                    raise ValueError("Unexpected range")
                data = r.read(end - start)
                if len(data) != end - start:
                    raise OSError("Truncated range")
                tmp = path.with_suffix(".part")
                tmp.write_bytes(data)
                tmp.replace(path)
                return data
        except OSError:
            if attempt == 4:
                raise
            time.sleep(2**attempt)


def directory():
    """Verify the pinned ZIP64 central directory before reading samples."""
    ROOT.mkdir(parents=True, exist_ok=True)
    index = Path("local/ua-index.bin")
    data = index.read_bytes() if index.exists() else fetch(START, SIZE)
    if hashlib.sha256(data).hexdigest() != PIN:
        raise ValueError("Index changed")
    return zipfile.ZipFile(io.BytesIO(data))


def blocks(archive, split, count, *, annotations_only=False):
    """Yield archive-order pairs in bounded chunks with CRC checks."""
    ann, images = (
        [
            i
            for i in archive.infolist()
            if f"/{split}/{kind}/" in i.filename and i.file_size
        ]
        for kind in ["ann", "img"]
    )
    if len(ann) != len(images) or count > len(ann):
        raise ValueError("Unexpected split size")
    for first in range(0, count, 512):
        stop = min(count, first + 512)
        parts = []
        for entries in [ann, images]:
            if annotations_only and entries is images:
                parts.append([None] * (stop - first))
                break
            start = entries[first].header_offset
            end = (
                entries[stop].header_offset
                if stop < len(entries)
                else entries[-1].header_offset + entries[-1].compress_size + 1024
            )
            archive.fp = io.BytesIO(fetch(START + start, min(START + end, SIZE)))
            values = []
            for item in entries[first:stop]:
                import copy

                entry = copy.copy(item)
                entry.header_offset -= start
                entry._end_offset = None
                values.append(archive.read(entry))
            parts.append(values)
        if any(
            Path(ann[i].filename).stem != Path(images[i].filename).stem
            for i in range(first, stop)
        ):
            raise ValueError("Mismatched annotation")
        yield first, zip(*parts, strict=True)
