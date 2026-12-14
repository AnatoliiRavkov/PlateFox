"""Run FastALPR on a folder in its own environment (local/envs/fastalpr).

local\\envs\\fastalpr\\Scripts\\python.exe benchmarks/ext_fastalpr.py IMAGES OUT.json
Does not import PlateFox. Records boxes, text and per-image wall time.
"""
import json
import sys
from pathlib import Path
from time import perf_counter

from fast_alpr import ALPR


def main(folder, out, detector="yolo-v9-t-640-license-plate-end2end", ocr="cct-s-v2-global-model"):
    alpr = ALPR(detector_model=detector, ocr_model=ocr, ocr_device="cpu",
                detector_providers=["CPUExecutionProvider"])
    files = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    alpr.predict(str(files[0]))
    results = {}
    for path in files:
        start = perf_counter()
        preds = alpr.predict(str(path))
        ms = 1000 * (perf_counter() - start)
        rows = []
        for p in preds:
            box = p.detection.bounding_box
            text = p.ocr.text if p.ocr else ""
            conf = p.ocr.confidence if p.ocr else 0.0
            if isinstance(conf, list):
                conf = sum(conf) / max(1, len(conf))
            rows.append({"text": text, "bbox": [box.x1, box.y1, box.x2, box.y2],
                         "det_conf": float(p.detection.confidence), "conf": float(conf)})
        results[path.name] = {"ms": round(ms, 2), "plates": rows}
    Path(out).write_text(json.dumps({"detector": detector, "ocr": ocr, "results": results}, indent=1),
                         encoding="utf8")
    print(out, len(results))


if __name__ == "__main__":
    main(*sys.argv[1:])
