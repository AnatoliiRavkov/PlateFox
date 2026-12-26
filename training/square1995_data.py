"""Fetch only the two-row UA-1995 crops of the AUTO.RIA Numberplate Options Dataset (CC BY 4.0).

The 12.7 GB archive is read by ranges and not stored. Splits of the archive are kept. Restarting
continues after the last finished file.

python -m training.square1995_data [--folder D:/platefox-square1995] [--list]
"""
import argparse
import json
import re
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

from training.peek_zip import Remote

NAME = "autoriaNumberplateOptionsDataset2-2024-05-11"
URL = f"https://nomeroff.net.ua/datasets/{NAME}.zip"
REGION, LETTERS = 3, "ABCEHIKMOPTX"
CYRILLIC = str.maketrans("\u0410\u0412\u0421\u0415\u041d\u0406\u041a\u041c\u041e\u0420\u0422\u0425", LETTERS)


def index(folder, others=False, tractor=False):
    """Return two-row UA-1995 rows; with others=True, val and test rows of all other two-row plates.

    tractor=True: plates of other classes with the same text form, 12345 AB. In this archive those are
    mostly Ukrainian tractor and trailer plates filed under "su".
    """
    path = folder / ("tractor.json" if tractor else "others.json" if others else "index.json")
    if path.exists():
        return json.loads(path.read_text("utf8"))
    remote, rows = Remote(URL), []
    with zipfile.ZipFile(remote) as archive:
        items = [i for i in archive.infolist() if not i.is_dir()]
        pictures = {}
        for i in items:
            parts = i.filename.split("/")
            if len(parts) == 4 and parts[2] == "img":
                pictures[parts[1], Path(parts[3]).stem] = i
        for split in ("val", "test") if others else ("val", "test", "train"):
            notes = sorted((i for i in items if f"/{split}/ann/" in i.filename), key=lambda i: i.header_offset)
            for k in range(0, len(notes), 4000):
                group = notes[k:k + 4000]
                remote.prefetch([(group[0].header_offset, group[-1].header_offset + group[-1].compress_size + 1024)])
                for item in group:
                    data = json.loads(archive.read(item))
                    if (str(data.get("region_id")) == str(REGION)) == (others or tractor) or str(data.get("count_lines")) != "2":
                        continue
                    picture = pictures.get((split, Path(item.filename).stem))
                    if picture is None:
                        continue
                    text = data.get("description", "").strip().upper().translate(CYRILLIC)
                    if tractor and not re.fullmatch(rf"[0-9]{{5}}[{LETTERS}]{{2}}", text):
                        continue
                    rows.append({"split": split, "region": int(data.get("region_id", 0)), "name": Path(item.filename).stem, "text": text,
                                 "checked": str(data.get("moderation", {}).get("isModerated")) == "1",
                                 "file": picture.filename, "offset": picture.header_offset,
                                 "packed": picture.compress_size, "size": picture.file_size, "crc": picture.CRC})
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows, ensure_ascii=False), "utf8")
    tmp.replace(path)
    return rows


def picture(row):
    """Read one member by its byte span and verify the CRC."""
    import zlib

    end = row["offset"] + row["packed"] + 2048
    for attempt in range(4):
        try:
            with urlopen(Request(URL, headers={"Range": f"bytes={row['offset']}-{end}"}), timeout=60) as reply:
                raw = reply.read()
            break
        except OSError:
            if attempt == 3:
                raise
    method = int.from_bytes(raw[8:10], "little")
    start = 30 + int.from_bytes(raw[26:28], "little") + int.from_bytes(raw[28:30], "little")
    data = raw[start:start + row["packed"]]
    if method == 8:
        data = zlib.decompress(data, -15)
    if zlib.crc32(data) != row["crc"]:
        raise ValueError(f"Broken file {row['file']}")
    return data


def fetch(folder, rows):
    def one(row):
        path = folder / row["split"] / (re.sub(r'[<>:"/\\|?*]', "_", row["name"]) + Path(row["file"]).suffix)
        if not path.exists():
            data = picture(row)
            tmp = path.with_suffix(".part")
            tmp.write_bytes(data)
            tmp.replace(path)

    for split in ("val", "test", "train"):
        (folder / split).mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(6) as pool:
        for n, _ in enumerate(pool.map(one, rows), 1):
            if n % 200 == 0:
                print(f"{n}/{len(rows)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("D:/platefox-square1995"))
    parser.add_argument("--tractor", action="store_true", help="12345 AB plates of other classes")
    parser.add_argument("--others", action="store_true", help="Two-row plates of other types, up to 100 per type")
    parser.add_argument("--list", action="store_true", help="Only show how much there is")
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    if args.tractor:
        plates = index(args.folder, tractor=True)
        print(Counter((r["split"], r["region"]) for r in plates))
        fetch(args.folder / "tractor", plates)
        raise SystemExit
    if args.others:
        chosen, taken = [], Counter()
        for row in sorted(index(args.folder, True), key=lambda r: r["crc"]):  # the checksum order is arbitrary
            taken[row["split"], row["region"]] += 1
            if taken[row["split"], row["region"]] <= 100:
                chosen.append(row)
        print(sorted(taken.items()))
        fetch(args.folder / "others", chosen)
        raise SystemExit
    found = index(args.folder)
    for split in ("train", "val", "test"):
        part = [r for r in found if r["split"] == split]
        good = [r for r in part if re.fullmatch(rf"[0-9]{{5}}[{LETTERS}]{{2}}", r["text"])]
        print(split, len(part), "usual text", len(good), "unique", len({r["text"] for r in good}),
              "MB", round(sum(r["packed"] for r in part) / 1e6), Counter(len(r["text"]) for r in part).most_common(4))
    if not args.list:
        fetch(args.folder, found)
        print("Ready:", args.folder)
