"""Collect freely licensed Ukrainian plate photos from Wikimedia Commons for evaluation.

python -m benchmarks.commons_ua download     # local/commons-ua/images + manifest.jsonl
python -m benchmarks.commons_ua draft        # model proposals for human review

Images stay in local/ (never committed or redistributed). The manifest keeps title,
author, license and source URL for attribution. Labels are NOT taken from model
output: draft.json only helps a reviewer, and verified labels go to labels.json.
"""
import hashlib
import json
import sys
import time
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen

API = "https://commons.wikimedia.org/w/api.php"
ROOT = Path("local/commons-ua")
START = "Category:License plates of Ukraine"
AGENT = {"User-Agent": "platefox-eval/0.2 (offline ANPR evaluation; non-commercial research)"}
FREE = ("cc0", "public domain", "pd", "cc by", "cc-by", "cc by-sa", "cc-by-sa")
SKIP_CATS = ("Donetsk People's Republic",)


def call(**params):
    query = "&".join(f"{k}={quote(str(v), safe='|:')}" for k, v in params.items())
    error = None
    for attempt in range(6):
        try:
            with urlopen(Request(f"{API}?format=json&{query}", headers=AGENT), timeout=60) as r:
                return json.load(r)
        except OSError as exc:
            error = exc
            time.sleep(5 * 2 ** attempt)
    raise OSError(f"Commons API unavailable: {error}")


def fetch(url):
    """Download one file politely, honoring HTTP 429 Retry-After."""
    from urllib.error import HTTPError

    for attempt in range(8):
        try:
            with urlopen(Request(url, headers=AGENT), timeout=120) as r:
                return r.read()
        except HTTPError as exc:
            if exc.code != 429 or attempt == 7:
                raise
            wait = exc.headers.get("Retry-After")
            time.sleep(int(wait) if wait and wait.isdigit() else 30 * (attempt + 1))
    raise OSError("unreachable")


def shrink(raw, limit=1600):
    """Keep at most `limit` px on the long side; re-encode as high-quality JPEG."""
    import io

    from PIL import Image, ImageOps

    with Image.open(io.BytesIO(raw)) as im:
        if max(im.size) <= limit:
            return raw
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((limit, limit), Image.Resampling.LANCZOS)
        out = io.BytesIO()
        im.save(out, "JPEG", quality=93)
        return out.getvalue()


def walk(category, depth, seen):
    """Yield file titles below a category, breadth limited by depth."""
    if category in seen or any(s in category for s in SKIP_CATS):
        return
    seen.add(category)
    cont = {}
    while True:
        try:
            data = call(action="query", list="categorymembers", cmtitle=category,
                        cmlimit=500, **cont)
        except OSError as exc:
            print("skip category", category, exc, flush=True)
            return
        time.sleep(.2)
        for m in data["query"]["categorymembers"]:
            if m["ns"] == 6:
                yield m["title"], category
            elif m["ns"] == 14 and depth > 0:
                yield from walk(m["title"], depth - 1, seen)
        if "continue" not in data:
            return
        cont = {"cmcontinue": data["continue"]["cmcontinue"]}


def download():
    images = ROOT / "images"
    images.mkdir(parents=True, exist_ok=True)
    manifest = ROOT / "manifest.jsonl"
    done = {json.loads(x)["title"] for x in manifest.read_text("utf8").splitlines()} if manifest.exists() else set()
    hashes = {json.loads(x)["sha256"] for x in manifest.read_text("utf8").splitlines()} if manifest.exists() else set()
    listing = ROOT / "titles.json"
    if listing.exists():
        files = json.loads(listing.read_text("utf8"))
    else:
        files = {}
        for title, cat in walk(START, 4, set()):
            files.setdefault(title, cat)
        listing.write_text(json.dumps(files, ensure_ascii=False, indent=0), "utf8")
    print("titles", len(files), flush=True)
    kept = skipped = 0
    for title, cat in files.items():
        if title in done or not title.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
            continue
        page = next(iter(call(action="query", prop="imageinfo", titles=title,
                              iiprop="url|extmetadata|mime|size", iiurlwidth=1280)["query"]["pages"].values()))
        info = (page.get("imageinfo") or [{}])[0]
        meta = info.get("extmetadata", {})
        lic = meta.get("LicenseShortName", {}).get("value", "")
        if not lic.lower().startswith(FREE):
            skipped += 1
            continue
        # Originals are served from cache; on-demand thumbnails are heavily rate limited.
        raw = shrink(fetch(info["url"]))
        digest = hashlib.sha256(raw).hexdigest()
        if digest in hashes:
            continue
        hashes.add(digest)
        suffix = ".png" if raw[:4] == b"\x89PNG" else ".jpg"
        (images / (digest[:16] + suffix)).write_bytes(raw)
        row = {"title": title, "category": cat, "sha256": digest, "file": digest[:16] + suffix,
               "license": lic, "license_url": meta.get("LicenseUrl", {}).get("value", ""),
               "artist": meta.get("Artist", {}).get("value", ""),
               "date": meta.get("DateTimeOriginal", {}).get("value", ""),
               "source": info.get("descriptionurl", ""), "width": info.get("width"),
               "height": info.get("height")}
        with manifest.open("a", encoding="utf8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        kept += 1
        time.sleep(2)
    print("downloaded", kept, "non-free skipped", skipped)


PROFILES = ("ua-balanced", "ua-accurate", "ua-auto")


def manifest_rows():
    return [json.loads(x) for x in (ROOT / "manifest.jsonl").read_text("utf8").splitlines()]


def draft():
    """PlateFox predictions per profile with per-image time (also used by score)."""
    from time import perf_counter

    from platefox import PlateRecognizer

    rows = manifest_rows()
    out = {}
    for profile in PROFILES:
        with PlateRecognizer(model=profile, model_dir="local/hub-installed", offline=True,
                             device="cpu", intra_op_num_threads=2) as reader:
            reader.recognize(str(ROOT / "images" / rows[0]["file"]))
            results = {}
            for row in rows:
                start = perf_counter()
                res = reader.recognize(str(ROOT / "images" / row["file"]))
                results[row["file"]] = {
                    "ms": round(1000 * (perf_counter() - start), 2),
                    "plates": [{"text": r.text, "bbox": list(r.bbox), "conf": round(r.confidence, 3)}
                               for r in res]}
            out[profile] = results
    (ROOT / "platefox.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), "utf8")
    print("platefox", {k: len(v) for k, v in out.items()})


def systems():
    """All available prediction files: PlateFox profiles and external tools."""
    found = {}
    path = ROOT / "platefox.json"
    if path.exists():
        found.update(json.loads(path.read_text("utf8")))
    for name in ("fastalpr", "nomeroff"):
        path = ROOT / f"{name}.json"
        if path.exists():
            found[name] = json.loads(path.read_text("utf8"))["results"]
    return found


def review():
    """Write the labeling page next to the images. Proposals come from every system."""
    import shutil

    preds = systems()
    files = []
    for row in manifest_rows():
        proposals = [{"src": name, "text": p["text"], "bbox": p["bbox"]}
                     for name, res in preds.items() for p in res.get(row["file"], {}).get("plates", [])]
        from PIL import Image

        with Image.open(ROOT / "images" / row["file"]) as im:
            width, height = im.size
        files.append({"file": row["file"], "width": width, "height": height,
                      "license": row["license"], "source": row["source"], "proposals": proposals})
    (ROOT / "review-data.js").write_text("const DATA = " + json.dumps({"files": files}, ensure_ascii=False)
                                         + ";\n", "utf8")
    shutil.copyfile(Path(__file__).with_name("commons_review.html"), ROOT / "review.html")
    print("open", (ROOT / "review.html").resolve(), "files", len(files))


def canonical(text):
    table = str.maketrans("АВЕКМНОРСТХІ", "ABEKMHOPCTXI")
    return "".join(ch for ch in text.upper().translate(table) if ch.isalnum())


def score():
    """Compare every system on verified labels only (labels.json from the review page)."""
    import numpy as np

    from platefox.detector import iou

    labels = json.loads((ROOT / "labels.json").read_text("utf8"))
    report = {}
    for name, res in systems().items():
        for subset in ("all", "night", "day"):
            c = {"images": 0, "plates": 0, "readable": 0, "detected": 0, "exact": 0,
                 "predictions": 0, "false_boxes": 0, "negatives": 0, "negatives_with_output": 0}
            times = []
            for file, lab in labels.items():
                if file not in res or (subset == "night") != lab["night"] and subset != "all":
                    continue
                pred = res[file]
                c["images"] += 1
                if pred.get("ms") is not None:
                    times.append(pred["ms"])
                gold = [dict(p) for p in lab["plates"]]
                c["plates"] += len(gold)
                c["readable"] += sum(bool(p["text"]) for p in gold)
                c["predictions"] += len(pred["plates"])
                if not gold:
                    c["negatives"] += 1
                    c["negatives_with_output"] += bool(pred["plates"])
                for p in sorted(pred["plates"], key=lambda q: -(q.get("conf") or q.get("det_conf") or 0)):
                    overlaps = [iou(p["bbox"], g["bbox"]) for g in gold]
                    if overlaps and max(overlaps) >= .5:
                        g = gold.pop(int(np.argmax(overlaps)))
                        c["detected"] += 1
                        c["exact"] += int(bool(g["text"]) and canonical(p["text"]) == canonical(g["text"]))
                    else:
                        c["false_boxes"] += 1
            if times:
                c["ms_median"] = round(float(np.median(times)), 1)
                c["ms_p95"] = round(float(np.percentile(times, 95)), 1)
            report[f"{name}/{subset}"] = c
    (ROOT / "score.json").write_text(json.dumps(report, indent=1), "utf8")
    for key, c in report.items():
        print(key, c)


if __name__ == "__main__":
    {"download": download, "draft": draft, "review": review, "score": score}[sys.argv[1]]()
