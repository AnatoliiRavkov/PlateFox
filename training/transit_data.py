"""Fetch the AUTO.RIA Numberplate OCR UA-transit Dataset 2024-04-04 as small network inputs.

The 6.4 GB archive (CC BY 4.0, Copyright 2024 ARS Online OU) is read by ranges and not stored:
each plate is inverted as in platefox.recognizer and kept as a 128x24 row plus a 48x12 color
thumbnail. The test split is never fetched here. Restarting continues after the last full part.

python -m training.transit_data [--limit N]
"""
import argparse
import io
import json
import re
import time
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from platefox.standard import sequence_tensor
from training.peek_zip import Remote

URL = "https://nomeroff.net.ua/datasets/autoriaNumberplateOcrUa-transit-2024-04-04.zip"
FOLDER, PART = Path("local/transit-real"), 500
TEXT = re.compile(r"[T\d]\d[ABCEHIKMOPTXDFGLYZ]{2}\d{4}")


def upright(crop):
    """The same view as PlateRecognizer._read_red."""
    view = ImageOps.invert(crop.convert("RGB"))
    if 1.3 * view.height < view.width <= 2.3 * view.height:
        view = view.resize((3 * view.height, view.height))
    return view


def fetch(archive, split, limit):
    entries = sorted((i for i in archive.infolist() if f"/{split}/img/" in i.filename and not i.is_dir()),
                     key=lambda i: i.header_offset)[:limit]
    notes = {Path(i.filename).stem: i for i in archive.infolist() if f"/{split}/ann/" in i.filename and not i.is_dir()}
    names = FOLDER / f"{split}-labels.json"
    if names.exists():
        labels = json.loads(names.read_text("utf8"))
    else:
        labels = {}
        ordered = sorted(notes.items(), key=lambda item: item[1].header_offset)
        for n, (stem, info) in enumerate(ordered):
            note = json.loads(archive.read(info))
            labels[stem] = [note.get("description", ""), str(note.get("count_lines")),
                            int((note.get("moderation") or {}).get("isModerated", 0))]
            if n % 200 == 0:
                print(f"\r{split}: подписи {n}/{len(ordered)}   ", end="", flush=True)
        print()
        tmp = names.with_suffix(".tmp")
        tmp.write_text(json.dumps(labels), "utf8")
        tmp.replace(names)
    parts = [entries[k:k + PART] for k in range(0, len(entries), PART)]
    began, fresh = time.monotonic(), 0
    for n, part in enumerate(parts):
        path = FOLDER / f"{split}-{n:03}.npz"
        if path.exists():
            continue
        rows, thumbs, texts = [], [], []
        for info in part:
            text, lines, checked = labels.get(Path(info.filename).stem, ("", "", 0))
            if lines != "1" or not checked or not TEXT.fullmatch(text):
                continue
            crop = Image.open(io.BytesIO(archive.read(info))).convert("RGB")
            row = sequence_tensor(upright(crop))
            if row is None:
                continue
            rows.append(np.rint(row * 255).astype(np.uint8))
            thumbs.append(np.asarray(crop.resize((48, 12), Image.Resampling.BOX)))
            texts.append(text)
        tmp = FOLDER / "new.npz"
        np.savez_compressed(tmp, rows=np.array(rows, np.uint8).reshape(-1, 1, 24, 128),
                            thumbs=np.array(thumbs, np.uint8).reshape(-1, 12, 48, 3), texts=np.array(texts, "U8"))
        tmp.replace(path)
        fresh += 1
        left = (time.monotonic() - began) / fresh * (len(parts) - n - 1) / 60
        print(f"\r{split}: часть {n + 1}/{len(parts)}, номеров {len(texts)}, осталось ~{left:.0f} мин   ", end="", flush=True)
    print()


def load(split):
    files = sorted(FOLDER.glob(f"{split}-[0-9]*.npz"))
    data = [np.load(f) for f in files]
    return tuple(np.concatenate([d[k] for d in data]) for k in ("rows", "texts", "thumbs"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, help="Images per split, for a quick check")
    parser.add_argument("--split", choices=["train", "val"], action="append")
    args = parser.parse_args()
    FOLDER.mkdir(parents=True, exist_ok=True)
    done = FOLDER / "done.json"
    if done.exists():
        print("Данные уже готовы.")
        return
    with zipfile.ZipFile(Remote(URL, 4 << 20)) as archive:
        for split in args.split or ("val", "train"):
            fetch(archive, split, args.limit)
    if not args.limit and not args.split:
        done.write_text(json.dumps({"url": URL}), "utf8")
    print("Готово:", FOLDER)


if __name__ == "__main__":
    main()
