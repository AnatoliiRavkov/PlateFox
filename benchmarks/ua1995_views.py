"""Compare UA-1995 OCR preprocessing on validation only."""

import io
import json
import zipfile
from collections import Counter

from PIL import Image

from benchmarks.ua1995 import ROOT, SIZE, START, block, unpack
from benchmarks.ua_originals import canonical
from platefox import PlateRecognizer
from platefox.standard import sequence_tensor
from training.train_ua1995 import selection


def validation():
    with zipfile.ZipFile(io.BytesIO(block(START, SIZE))) as z:

        def labels(split):
            return {
                key: canonical(json.loads(raw)["description"].strip())
                for g in selection(split, True)[0]
                for key, raw in unpack(z, g)
            }

        blocked = set(labels("test").values())
        names = labels("val")
        for group in selection("val", True)[1]:
            for key, raw in unpack(z, group):
                label = names[key]
                if label in blocked:
                    continue
                with Image.open(io.BytesIO(raw)) as image:
                    crop = image.convert("RGB")
                if sequence_tensor(crop) is not None:
                    blocked.add(label)
                    yield crop, label


def main():
    path = ROOT / "full" / "ocr.json"
    crops, labels = zip(*validation(), strict=True)
    print("Validation", len(labels), flush=True)
    with PlateRecognizer(
        device="cpu",
        offline=True,
        intra_op_num_threads=2,
        detector_manifest="local/detection-v2/full/detector.json",
        ocr_manifest=path,
    ) as reader:
        net = reader.ocr.net
        original = net.cfg.copy()
        options = [
            {},
            {"views": 5},
            {"perspective_retry": True},
            {"refine_rows": True, "early_exit": 0.99},
        ]
        options.append({**options[-1], "retry_original": True})
        options.append({**options[-1], "trim_vertical": True})
        options.append({**options[-1], "glyph_vote": True})
        for flags in options:
            net.cfg.update(original)
            for name in ("views", "perspective_retry", "early_exit", "refine_rows"):
                net.cfg.pop(name, None)
            net.cfg.update(flags)
            predictions = reader.ocr.recognize_batch(crops)
            errors = Counter()
            for label, (text, scores, _) in zip(labels, predictions, strict=True):
                if sum(scores) / len(scores) < reader.threshold:
                    errors["reject"] += 1
                else:
                    errors[sum(a != b for a, b in zip(label, text, strict=True))] += 1
            print(flags, errors, flush=True)


if __name__ == "__main__":
    main()
