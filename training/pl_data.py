"""Fetch the AUTO.RIA Numberplate OCR EU Dataset 2023-06-26 as small network inputs.

The 11.4 GB archive (CC BY 4.0, Copyright 2018-2023 ARS Online OU) is read by ranges and not
stored: each one-line plate is kept as a 128x24 row with its text and country. From the test split
only the Polish plates are kept, in a file that training never opens. Restarting continues after
the last full part.

python -m training.pl_data [--limit N]
"""
import argparse
import io
import json
import re
import time
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from platefox.standard import sequence_tensor
from training.peek_zip import Remote

URL = "https://nomeroff.net.ua/datasets/autoriaNumberplateOcrEu-2023-06-26.zip"
FOLDER, PART = Path("local/eu-plates"), 400
TEXT = re.compile(r"[0-9A-Z]{4,9}")
# Labels without a country: only this shape is safely Polish, other countries share the shorter ones.
UNTAGGED = re.compile(r"(?:B|C|D|E|F|G|K|L|N|O|P|R|S|T|W|Z)[A-Z]{2}\d{5}")


def clean(text):
    return re.sub(r"[\s\-.·]", "", text).upper()


def notes(archive, split):
    """Text, country, lines and moderation by image name."""
    path = FOLDER / f"{split}-notes.json"
    if path.exists():
        return json.loads(path.read_text("utf8"))
    out = {}
    entries = sorted((i for i in archive.infolist() if f"/{split}/ann/" in i.filename and not i.is_dir()),
                     key=lambda i: i.header_offset)
    for n, info in enumerate(entries):
        d = json.loads(archive.read(info))
        out[Path(info.filename).stem] = [clean(d.get("description") or ""), d.get("country"), str(d.get("count_lines")),
                                         int((d.get("moderation") or {}).get("isModerated", 0))]
        if n % 500 == 0:
            print(f"\r{split}: подписи {n}/{len(entries)}   ", end="", flush=True)
    print()
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(out), "utf8")
    tmp.replace(path)
    return out


def usable(note, split):
    text, country, lines, checked = note
    return bool(checked and lines not in ("2", "3") and TEXT.fullmatch(text) and (split != "test" or country == "pl"))


def fetch(remote, archive, split, limit):
    labels = notes(archive, split)
    entries = sorted((i for i in archive.infolist() if f"/{split}/img/" in i.filename and not i.is_dir()
                      and usable(labels.get(Path(i.filename).stem, ("", None, "", 0)), split)),
                     key=lambda i: i.header_offset)[:limit]
    parts = [entries[k:k + PART] for k in range(0, len(entries), PART)]
    began, fresh = time.monotonic(), 0
    for n, part in enumerate(parts):
        path = FOLDER / f"{split}-{n:03}.npz"
        if path.exists():
            continue
        rows, texts, countries = [], [], []
        for k in range(0, len(part), 100):
            group = part[k:k + 100]
            if split != "test":   # test plates are scattered, reading whole spans would waste traffic
                remote.prefetch([(i.header_offset, i.header_offset + i.compress_size + 1000) for i in group], 6)
            for info in group:
                try:
                    row = sequence_tensor(Image.open(io.BytesIO(archive.read(info))).convert("RGB"))
                except (OSError, zipfile.BadZipFile):   # a broken picture inside the archive
                    continue
                if row is None:
                    continue
                text, country, _, _ = labels[Path(info.filename).stem]
                rows.append(np.rint(row * 255).astype(np.uint8))
                texts.append(text)
                countries.append(country or ("pl?" if UNTAGGED.fullmatch(text) else ""))
        tmp = FOLDER / "new.npz"
        np.savez_compressed(tmp, rows=np.array(rows, np.uint8).reshape(-1, 1, 24, 128),
                            texts=np.array(texts, "U9"), countries=np.array(countries, "U3"))
        tmp.replace(path)
        fresh += 1
        left = (time.monotonic() - began) / fresh * (len(parts) - n - 1) / 60
        print(f"\r{split}: часть {n + 1}/{len(parts)}, номеров {len(texts)}, осталось ~{left:.0f} мин   ", end="", flush=True)
    print()


def load(split):
    data = [np.load(f) for f in sorted(FOLDER.glob(f"{split}-[0-9]*.npz"))]
    return tuple(np.concatenate([d[k] for d in data]) for k in ("rows", "texts", "countries"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, help="Images per split, for a quick check")
    parser.add_argument("--split", choices=["train", "val", "test"], action="append")
    args = parser.parse_args()
    FOLDER.mkdir(parents=True, exist_ok=True)
    done = FOLDER / "done.json"
    if done.exists():
        print("Данные уже готовы.")
        return
    remote = Remote(URL, 1 << 20)
    with zipfile.ZipFile(remote) as archive:
        for split in args.split or ("test", "val", "train"):
            fetch(remote, archive, split, args.limit)
    if not args.limit and not args.split:
        done.write_text(json.dumps({"url": URL}), "utf8")
    print("Готово:", FOLDER)


if __name__ == "__main__":
    main()
