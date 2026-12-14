"""Cheaper routing between the modern (LLDDDDLL) and UA-1995 (DDDDDLL) OCR.

python -m benchmarks.ua_routing cache local/ua-routing.pkl
python -m benchmarks.ua_routing eval local/ua-routing.pkl

The cache step reads the same crops as benchmarks.ua_formats (modern AUTO.RIA
test crops filtered by cached test hashes, UA-1995 test crops after the
benchmarks.ua1995 exclusions) and stores, per crop, single-view and five-view
prefix margins, both full readings and per-stage CPU times. The eval step
replays routing rules on that cache without rerunning the networks.
"""
import hashlib
import io
import json
import pickle
import sys
import zipfile
from collections import Counter
from time import perf_counter

import numpy as np


def legacy_crops():
    """Yield UA-1995 test crops with the exclusions of benchmarks.ua1995.evaluate."""
    from benchmarks.ua1995 import SIZE, START, block, groups, unpack
    from benchmarks.ua_originals import canonical, directory, records, values

    blocked = {canonical(t) for t in values("local/autoria/full", "texts")}
    hashes = values("local/autoria/full", "hashes")
    with directory() as z:
        for split in ("train", "val"):
            for row in records(z, split):
                blocked.update(canonical(r["region_attributes"].get("np") or "")
                               for r in row["regions"])
    labels = {}
    with zipfile.ZipFile(io.BytesIO(block(START, SIZE))) as z:
        for items in groups():
            for key, raw in unpack(z, items):
                if "/ann/" in items[0].filename:
                    labels[key] = canonical(json.loads(raw)["description"].strip())
                    continue
                label = labels.pop(key)
                digest = hashlib.sha256(raw).hexdigest()
                if not label or label in blocked or digest in hashes:
                    continue
                blocked.add(label)
                hashes.add(digest)
                yield raw, label


def modern_val():
    """Yield modern AUTO.RIA validation crops whose hashes are in the cached val split."""
    from pathlib import Path

    from benchmarks.ua_originals import canonical
    from training.autoria_sample import blocks, directory

    hashes = set()
    for path in Path("local/autoria/full").glob("val-*.npz"):
        with np.load(path) as data:
            hashes.update(data["hashes"].tolist())
    if not hashes:
        raise FileNotFoundError("Missing modern val hashes")
    with directory() as archive:
        count = sum("/val/ann/" in i.filename and i.file_size > 0 for i in archive.infolist())
        for _, pairs in blocks(archive, "val", count):
            for ann, raw in pairs:
                digest = hashlib.sha256(raw).hexdigest()
                if digest in hashes:
                    hashes.remove(digest)
                    yield raw, canonical(json.loads(ann)["description"].strip())


def cache(out, split="test"):
    from benchmarks.ua1995_views import validation
    from benchmarks.ua_formats import modern
    from examples.ua_auto import ua_reader
    from platefox.cnn import ensemble
    from platefox.ocr import ua_prefix_margin
    from platefox.preprocessing import read
    from platefox.standard import sequence_tensor
    from platefox.types import Detection

    records = []
    with ua_reader() as reader:
        ocr = reader.ocr
        sources = ((("modern", modern()), ("legacy", legacy_crops())) if split == "test"
                   else (("modern", modern_val()), ("legacy", validation())))
        for kind, source in sources:
            for raw, label in source:
                im = read(raw)
                crop = reader.rectifier.crop(im, Detection((0, 0, *im.size), 1.))
                t0 = perf_counter()
                row = sequence_tensor(crop)
                t1 = perf_counter()
                rec = {"kind": kind, "label": label, "prep_ms": 1000 * (t1 - t0)}
                if row is None:
                    rec["row"] = False
                    records.append(rec)
                    continue
                rec["row"] = True
                t = perf_counter()
                m1 = next(iter(ocr.net.run([row])))[0]
                l1 = next(iter(ocr.legacy.net.run([row])))[0]
                rec["single_ms"] = 1000 * (perf_counter() - t)
                rec["single_margin"] = ua_prefix_margin(m1, l1)
                rec["single_modern"] = float(np.log(np.maximum(m1.max(1), 1e-12)).mean())
                rec["single_legacy"] = float(np.log(np.maximum(l1.max(1), 1e-12)).mean())
                t = perf_counter()
                (me,), (le,) = next(ensemble(ocr.net, [row])), next(ensemble(ocr.legacy.net, [row]))
                rec["ens_ms"] = 1000 * (perf_counter() - t)
                rec["ens_margin"] = ua_prefix_margin(me, le)
                t = perf_counter()
                rec["modern"] = ocr._read_rows([crop], [row])[0]
                rec["modern_ms"] = 1000 * (perf_counter() - t)
                t = perf_counter()
                rec["legacy"] = ocr.legacy._read_rows([crop], [row])[0]
                rec["legacy_ms"] = 1000 * (perf_counter() - t)
                records.append(rec)
                if len(records) % 500 == 0:
                    print(len(records), flush=True)
        threshold = reader.threshold
        validator = reader.validator
        for rec in records:
            for key in ("modern", "legacy"):
                if rec.get(key):
                    rec[key + "_final"] = finalize(rec[key], threshold, validator)
    with open(out, "wb") as f:
        pickle.dump(records, f)
    print("cached", Counter(r["kind"] for r in records))


def finalize(pred, threshold, validator):
    """Mirror PlateRecognizer._predict acceptance for a full-crop detection."""
    from benchmarks.ua_originals import canonical

    raw, scores, alts = pred
    conf = sum(scores) / max(1, len(scores))
    if not raw or conf < threshold:
        return None
    text = validator.validate(raw, scores, alts)[0] if validator else raw
    return canonical(text)


def route(rec, rule):
    """Return (chosen key or 'both', cost in ms) for one cached crop."""
    from platefox.ocr import choose_ua_format

    if not rec["row"]:
        return None, rec["prep_ms"]
    both = rec["prep_ms"] + rec["ens_ms"] + rec["modern_ms"] + rec["legacy_ms"]
    if rule == "current":
        pick = choose_ua_format(rec["modern"], rec["legacy"], rec["ens_margin"])
        return ("modern" if pick[0] == rec["modern"][0] and pick[1] == rec["modern"][1]
                else "legacy"), both
    lo, hi = rule
    m = rec["single_margin"]
    single = rec["prep_ms"] + rec["single_ms"]
    if m > hi:
        return "modern", single + rec["modern_ms"]
    if m < lo:
        return "legacy", single + rec["legacy_ms"]
    return route(rec, "current")[0], single + both - rec["prep_ms"]


def evaluate(records, rule):
    c = Counter()
    times = []
    for rec in records:
        key, ms = route(rec, rule)
        times.append(ms)
        c[rec["kind"] + "_tested"] += 1
        expected = "modern" if rec["kind"] == "modern" else "legacy"
        text = rec.get(key + "_final") if key else None
        if text is None:
            c[rec["kind"] + "_missed"] += 1
            continue
        c[rec["kind"] + "_returned"] += 1
        c[rec["kind"] + "_format"] += int(key == expected)
        ok = text == rec["label"]
        c[rec["kind"] + "_exact"] += int(ok)
        c[rec["kind"] + "_wrong"] += int(not ok)
    c["format"] = c["modern_format"] + c["legacy_format"]
    c["exact"] = c["modern_exact"] + c["legacy_exact"]
    c["wrong"] = c["modern_wrong"] + c["legacy_wrong"]
    c["missed"] = c["modern_missed"] + c["legacy_missed"]
    return dict(c), round(float(np.mean(times)), 2), round(float(np.percentile(times, 95)), 2)


def verify(route):
    """End-to-end recognize_plate on both sets, with or without routing."""
    from benchmarks.ua_formats import modern
    from benchmarks.ua_originals import canonical
    from platefox import PlateRecognizer

    c, times = Counter(), []
    with PlateRecognizer(device="cpu", offline=True, intra_op_num_threads=2,
                         detector_manifest="local/detection-v2/full/detector.json",
                         ocr_manifest="local/cnn-v4/ocr-perspective.json",
                         ua_1995_manifest="local/ua1995/full/ocr-vote.json",
                         ua_format_route=route) as reader:
        for kind, length, source in (("modern", 8, modern()), ("legacy", 7, legacy_crops())):
            for raw, label in source:
                start = perf_counter()
                result = reader.recognize_plate(raw)
                times.append(1000 * (perf_counter() - start))
                c[kind + "_tested"] += 1
                if result:
                    c[kind + "_returned"] += 1
                    c[kind + "_format"] += int(len(result.raw_text) == length)
                    c[kind + "_exact"] += int(canonical(result.text) == label)
    print(json.dumps({"route": route, **c, "ms_mean": round(float(np.mean(times)), 2),
                      "ms_median": round(float(np.median(times)), 2),
                      "ms_p95": round(float(np.percentile(times, 95)), 2)}), flush=True)


def main():
    mode, path = sys.argv[1:3]
    if mode in ("cache", "cache-val"):
        cache(path, "test" if mode == "cache" else "val")
        return
    if mode == "verify":
        lo, hi = map(float, path.split(","))
        verify(None)
        verify((lo, hi))
        return
    with open(path, "rb") as f:
        records = pickle.load(f)
    # Select thresholds on even-indexed crops, report odd-indexed crops separately.
    tune = [r for i, r in enumerate(records) if i % 2 == 0]
    hold = [r for i, r in enumerate(records) if i % 2 == 1]
    margins = np.array([r["single_margin"] for r in records if r["row"]])
    print("single-margin quantiles", np.percentile(margins, [1, 5, 25, 50, 75, 95, 99]).round(2))
    grid = [(lo, hi) for lo in (-8, -6, -4, -3, -2, -1, 0) for hi in (0, 1, 2, 3, 4, 6, 8) if lo <= hi]
    base = evaluate(tune, "current")
    print("tune current", base)
    ok = [g for g in grid if evaluate(tune, g)[0]["exact"] >= base[0]["exact"]
          and evaluate(tune, g)[0]["wrong"] <= base[0]["wrong"]]
    best = min(ok, key=lambda g: evaluate(tune, g)[1]) if ok else None
    for g in sorted(grid, key=lambda g: evaluate(tune, g)[1])[:5]:
        print("tune", g, evaluate(tune, g))
    print("selected", best)
    for name, part in (("holdout", hold), ("all", records)):
        print(name, "current", evaluate(part, "current"))
        if best:
            print(name, best, evaluate(part, best))


if __name__ == "__main__":
    main()
