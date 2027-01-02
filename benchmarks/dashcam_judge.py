"""One fixed comparison on a fresh labeled dashcam set. Written before the labels existed.

python -m benchmarks.dashcam_judge [profile ...]      # DASHCAM_SET=local/dashcam-jan

Per profile: square detector input, the released wide input, and the wide input with INT8 networks.
Counts only, never plate texts. Every comparison shows plates gained and lost, and the exact
two-sided sign test on them, so that a difference of a few plates is not taken for a result.
"""
import argparse
from collections import Counter
from math import comb
from time import perf_counter

import cv2
import numpy as np

from benchmarks.commons_ua import canonical
from benchmarks.dashcam_score import ROOT, load, match
from platefox import PlateRecognizer
from platefox.recognizer import INT8_PROFILES

PROFILES = ("ua-auto", "ua-balanced", "ua-dashcam", "ua-nano", "ua-accurate")


def sign_test(gained, lost):
    n, k = gained + lost, min(gained, lost)
    return 1.0 if not n else min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def variants(profile):
    options = {"model": profile, "model_dir": "local/hub-installed", "offline": True, "device": "cpu",
               "intra_op_num_threads": 1}
    out = {"square": PlateRecognizer(**options), "wide": PlateRecognizer(**options)}
    out["square"].detector.net.wide = None
    if profile in INT8_PROFILES:
        out["int8"] = PlateRecognizer(int8=True, **options)
    return out


def run(profile, rows):
    readers = variants(profile)
    counts = {k: Counter() for k in readers}
    times = {k: [] for k in readers}
    good = {k: set() for k in readers}
    for n, (frame, label) in enumerate(rows):
        image = cv2.imdecode(np.fromfile(ROOT / "images" / frame["file"], np.uint8), 1)
        gold = label["plates"]
        names = list(readers)
        if not n:
            for reader in readers.values():
                reader.recognize(image)
        for name in names[n % len(names):] + names[:n % len(names)]:
            start = perf_counter()
            out = readers[name].recognize(image)
            times[name].append(1000 * (perf_counter() - start))
            pairs = match([p.bbox for p in out], gold)
            c = counts[name]
            c["false"] += len(out) - len(pairs)
            for i, j in pairs:
                want = canonical(gold[j]["text"])
                kind = "unreadable" if not want else "exact" if canonical(out[i].text) == want else "wrong"
                c[kind] += 1
                if kind == "exact":
                    c["night" if label["night"] else "day"] += 1
                    c[frame["stratum"]] += 1
                    good[name].add((n, j))
    for name, c in counts.items():
        print(f"{profile:12} {name:6} exact {c['exact']:3} (day {c['day']}, night {c['night']}; random {c['random']}, "
              f"targeted {c['targeted']}) wrong {c['wrong']:2} on unreadable {c['unreadable']:2} false {c['false']:2} "
              f"| ms mean/P95 {np.mean(times[name]):.0f}/{np.percentile(times[name], 95):.0f}", flush=True)
    for old, new in (("square", "wide"), ("wide", "int8")):
        if new in good:
            gained, lost = len(good[new] - good[old]), len(good[old] - good[new])
            print(f"{profile:12} {old} to {new}: gained {gained}, lost {lost}, p = {sign_test(gained, lost):.3f}", flush=True)
    for reader in readers.values():
        reader.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("profiles", nargs="*", default=list(PROFILES))
    args = parser.parse_args()
    rows = load("test")
    texts = [canonical(g["text"]) for _, label in rows for g in label["plates"]]
    readable = [t for t in texts if t]
    print("set", ROOT, "frames", len(rows), "plates", len(texts), "readable", len(readable), "different", len(set(readable)))
    for profile in args.profiles:
        run(profile, rows)


if __name__ == "__main__":
    main()
