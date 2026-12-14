"""Compare Ukrainian and global OCR with shared detections and synthetic crops."""

import random
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from benchmarks.ua_road import dataset
from platevision import PlateRecognizer
from platevision.preprocessing import read
from training.generate import number
from training.train_cyrillic import FONTS


def synthetic(blocked, holdout=False):
    """Render strings disjoint from road labels with a held-out font."""
    path = Path("local/fonts/ptsans.ttf")
    assert sha256(path.read_bytes()).hexdigest() == FONTS["ptsans"]
    font = (
        ImageFont.load_default(100) if holdout else ImageFont.truetype(str(path), 100)
    )
    rng = random.Random(1891 if holdout else 989)
    rows = []
    while len(rows) < 100:
        label = number(rng)
        if label in blocked:
            continue
        blocked.add(label)
        im = Image.new("RGB", (520, 112), "white")
        ImageDraw.Draw(im).rectangle((0, 0, 40, 111), "#17559d")
        for j, c in enumerate(label):
            mask = font.getmask(c, "L")
            a = Image.fromarray(np.uint8(mask).reshape(mask.size[::-1]))
            w = 12 if c == "I" else rng.randint(36, 45)
            a = a.crop(a.getbbox()).resize((w, 76))
            im.paste(
                "black", (72 + 59 * j - w // 2, 18, 72 + 59 * j - w // 2 + w, 94), a
            )
        rows.append((im, label))
    return rows


def score(reader, rows):
    """Count exact strings, exact slots and abstentions at default threshold."""
    pred = reader.ocr.recognize_batch([p for p, _ in rows])
    exact = chars = empty = 0
    for (text, scores, _), (_, label) in zip(pred, rows, strict=True):
        if not scores or np.mean(scores) < reader.threshold:
            empty += 1
            continue
        exact += text == label
        chars += sum(a == b for a, b in zip(text, label))
    return exact, chars, empty


def main():
    """Evaluate identical crops without sending images or labels anywhere."""
    opts = {
        "model": "balanced",
        "model_dir": "local/road",
        "offline": True,
        "device": "cpu",
        "intra_op_num_threads": 2,
        "preprocessing": "opencv",
    }
    with (
        PlateRecognizer(**opts) as base,
        PlateRecognizer(**opts, ua_standard=True) as ua,
        PlateRecognizer(**opts, ua_sequence=True) as seq,
    ):
        road = []
        for _, group, label, data in dataset(Path("local/ua"), False):
            if group == "one_line":
                detections = base.detect(data)
                if len(detections) != 1:
                    raise ValueError("Expected one detection per source")
                road.append((base.rectifier.crop(read(data), detections[0]), label))
        from training.train_sequence import labels

        cfg = seq.ocr.net.cfg
        training = list(labels(cfg["train_count"]))
        if sha256("\n".join(training).encode()).hexdigest() != cfg["labels_sha256"]:
            raise ValueError("Training label mismatch")
        blocked = {s for _, s in road}
        if blocked.intersection(training):
            raise ValueError("Road label overlap")
        blocked.update(training)
        for reader in (base, ua, seq):
            inputs = [p for p, _ in road]
            reader.ocr.recognize_batch(inputs)
            times = []
            for _ in range(5):
                start = perf_counter()
                reader.ocr.recognize_batch(inputs)
                times.append(1000 * (perf_counter() - start) / len(inputs))
            print(
                reader.ocr.net.cfg["decoder"],
                "median batch ms per crop",
                round(float(np.median(times)), 3),
            )
        for name, rows in [
            ("road", road),
            (
                "road_half",
                [
                    (
                        im.resize(
                            (im.width // 2, im.height // 2), Image.Resampling.BOX
                        ),
                        s,
                    )
                    for im, s in road
                ],
            ),
            ("generated", synthetic(blocked)),
            ("pillow", synthetic(blocked, True)),
        ]:
            print(
                name,
                len(rows),
                "global",
                score(base, rows),
                "standard",
                score(ua, rows),
                "sequence",
                score(seq, rows),
            )


if __name__ == "__main__":
    main()
