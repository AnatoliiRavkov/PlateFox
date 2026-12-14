"""Evaluate pinned public photos without copying them into the repository."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import onnxruntime as ort

from benchmarks.road_cpu import EXPECTED, PHOTOS, REV, samples
from platevision import PlateRecognizer
from platevision.model_manager import ModelManager, digest, profile_configs

BASE = f"https://raw.githubusercontent.com/ria-com/nomeroff-net/{REV}/data/examples/"


def holdout(files, annotations):
    """Reject duplicate data, excluding calibration content and plate labels."""
    blocked = {s for group in EXPECTED for s in group}
    seen = set()
    result = []
    for path, sha in files.items():
        name = Path(path).name
        if not name.endswith(".jpeg"):
            continue
        (label,) = annotations[name]
        if sha in PHOTOS or label in blocked:
            continue
        if sha in seen:
            raise ValueError("Duplicate image")
        seen.add(sha)
        group = "two_line" if "multiline" in path else "one_line"
        result.append((name, group, label, sha))
    return result


def dataset(root, download):
    """Read fixed, individually hash-checked photos and upstream annotations."""
    hashes = json.loads(Path(__file__).with_name("ua_samples.json").read_text())
    manager = ModelManager(root / "downloads", auto_download=download)

    def get(path):
        local = root / Path(path).name
        if local.is_file() and digest(local) == hashes[path]:
            return local
        return manager.fetch(BASE + path, local.name, hashes[path])

    labels = {}
    for name in hashes:
        if name.endswith(".json"):
            labels.update(json.loads(get(name).read_bytes()))
    paths = {Path(p).name: p for p in hashes}
    return [
        (name, group, label, get(paths[name]).read_bytes())
        for name, group, label, _ in holdout(hashes, labels)
    ]


def scores(rows):
    """Exact frame matches and mean within-label success weighted equally by label."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["label"]].append(row["correct"])
    return {
        "frames": len(rows),
        "exact": sum(r["correct"] for r in rows),
        "empty": sum(not r["count"] for r in rows),
        "unique_labels": len(groups),
        "macro_exact": float(np.mean([np.mean(g) for g in groups.values()])),
        "extra_outputs": sum(max(0, r["count"] - 1) for r in rows),
    }


def evaluate(args, records, name, precision):
    """Time JPEG-to-result and separate detector ORT cost across the same frames."""
    manager = ModelManager(args.cache, offline=True)
    detector, ocr = manager.upstream(name)
    if precision == "int8":
        detector = args.qdq / name / "detector.json"
        meta = json.loads(detector.read_bytes())
        if (
            meta["parent"] != profile_configs(name)[0]
            or tuple(meta["calibration_sha256"]) != PHOTOS
        ):
            raise ValueError("Unexpected parent or calibration data")
    with PlateRecognizer(
        model=(detector, ocr),
        ua_stacked=args.ua_stacked,
        ua_cyrillic=args.ua_cyrillic,
        model_dir=args.cache,
        offline=True,
        device="cpu",
        preprocessing="opencv",
        intra_op_num_threads=args.threads,
    ) as r:
        session = r.detector.net.load()
        r.recognize_batch(samples(manager))
        timing, det_ms, rows = [], [], []
        original = ort.InferenceSession.run

        def timed(net, *a, **kw):
            t = perf_counter()
            result = original(net, *a, **kw)
            if net is session:
                det_ms.append((perf_counter() - t) * 1000)
            return result

        with patch.object(ort.InferenceSession, "run", timed):
            for rep in range(args.runs):
                for i, (file, group, label, data) in enumerate(records):
                    t = perf_counter()
                    results = r.recognize(data)
                    timing.append((perf_counter() - t) * 1000)
                    correct = [p.text for p in results] == [label]
                    if rep == 0:
                        rows.append(
                            {
                                "file": file,
                                "group": group,
                                "label": label,
                                "correct": correct,
                                "count": len(results),
                            }
                        )
                    elif rows[i]["correct"] != correct:
                        raise RuntimeError("Inconsistent prediction across repeats")
        assert len(det_ms) == len(timing)
        stats = {
            "ua_stacked": args.ua_stacked,
            "ua_cyrillic": args.ua_cyrillic,
            "model": name,
            "precision": precision,
            "threads": args.threads,
            "runs": args.runs,
            "detector_bytes": r.detector.net.path.stat().st_size,
            "ocr_bytes": r.ocr.net.path.stat().st_size,
            "detector_sha": digest(r.detector.net.path),
            "mean_ms": np.mean(timing),
            "median_ms": np.median(timing),
            "p95_ms": np.percentile(timing, 95),
            "detector_mean_ms": np.mean(det_ms),
        }
        for key in ("one_line", "two_line"):
            stats[key] = scores([row for row in rows if row["group"] == key])
        stats["missed_ids"] = [row["file"] for row in rows if not row["correct"]]
        return stats


def main():
    """Optionally download only the public evaluation set and compare profiles."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("local/road"))
    p.add_argument("--data", type=Path, default=Path("local/ua"))
    p.add_argument("--download", action="store_true")
    p.add_argument("--ua-stacked", action="store_true")
    p.add_argument("--ua-cyrillic", action="store_true")
    p.add_argument("--qdq", type=Path, default=Path("local/qdq"))
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--runs", type=int, default=2)
    p.add_argument("--models", nargs="+", default=["nano", "balanced", "accurate"])
    p.add_argument(
        "--precisions", nargs="+", choices=["fp32", "int8"], default=["fp32", "int8"]
    )
    args = p.parse_args()
    if args.runs < 1:
        p.error("Positive runs required")
    records = dataset(args.data, args.download)
    for name in args.models:
        for precision in args.precisions:
            print(json.dumps(evaluate(args, records, name, precision)), flush=True)


if __name__ == "__main__":
    main()
