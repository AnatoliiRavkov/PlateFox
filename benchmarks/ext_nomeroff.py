"""Run Nomeroff Net on a folder in its own environment (local/envs/nomeroff).

local\\envs\\nomeroff\\Scripts\\python.exe benchmarks/ext_nomeroff.py IMAGES OUT.json
Does not import PlateFox. Nomeroff Net is GPL-3.0 and downloads its own models.
"""
import json
import sys
from pathlib import Path
from time import perf_counter

from nomeroff_net import pipeline
from nomeroff_net.tools import unzip


def main(folder, out):
    reader = pipeline("number_plate_detection_and_reading", image_loader="opencv")
    files = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    reader([str(files[0])])
    results = {}
    for path in files:
        start = perf_counter()
        try:
            unpacked = unzip(reader([str(path)]))
            boxes, texts = unpacked[1][0], unpacked[-1][0]
        except Exception as exc:  # noqa: BLE001 - record and continue
            results[path.name] = {"ms": None, "error": type(exc).__name__, "plates": []}
            continue
        ms = 1000 * (perf_counter() - start)
        rows = [{"text": str(t), "bbox": [float(v) for v in b[:4]],
                 "det_conf": float(b[4]) if len(b) > 4 else None} for b, t in zip(boxes, texts)]
        results[path.name] = {"ms": round(ms, 2), "plates": rows}
    Path(out).write_text(json.dumps({"pipeline": "number_plate_detection_and_reading",
                                     "results": results}, indent=1), encoding="utf8")
    print(out, len(results))


if __name__ == "__main__":
    main(*sys.argv[1:])
