"""Train an isolated UA standard glyph MLP, independent of road images."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from training.export_onnx import export
from training.generate import LETTERS
from training.train_cyrillic import FONTS, samples

ALPHABET = LETTERS + "0123456789"
TRAIN = ["oswald", "roboto", "notosans"]


def strokes():
    """Supplement printed fonts with monoline outlines at several slants."""
    rng = np.random.default_rng(803)
    for i, char in enumerate(ALPHABET):
        for sample in range(96):
            img = np.zeros((112, 112), np.uint8)
            cv2.putText(
                img,
                char,
                (24, 88),
                cv2.FONT_HERSHEY_SIMPLEX,
                3,
                255,
                int(rng.integers(4, 12)),
                cv2.LINE_AA,
            )
            if char == "3" and sample % 2:
                # Alternate flat top, sloping diagonal and open lower bowl.
                img.fill(0)
                pen = int(rng.integers(6, 12))
                joint = int(rng.integers(44, 56))
                cv2.polylines(
                    img,
                    [np.int32([[32, 24], [77, 24], [joint, 51], [56, 51]])],
                    False,
                    255,
                    pen,
                    cv2.LINE_AA,
                )
                cv2.ellipse(img, (56, 70), (24, 19), 0, -90, 150, 255, pen, cv2.LINE_AA)
            dx, dy = rng.uniform(-0.25, 0.25, 2)
            img = cv2.warpAffine(
                img, np.float32([[1, dx, -56 * dx], [dy, 1, -56 * dy]]), (112, 112)
            )
            img = (img > 127).astype(np.float32)
            x, y, w, h = cv2.boundingRect(img.astype(np.uint8))
            yield (
                cv2.resize(
                    img[y : y + h, x : x + w], (14, 20), interpolation=cv2.INTER_AREA
                ).flatten(),
                i,
            )


def main():
    """Fit a small dense classifier with momentum SGD and check the exported model."""
    p = argparse.ArgumentParser()
    p.add_argument("--fonts", type=Path, default=Path("local/fonts"))
    p.add_argument("--out", type=Path, default=Path("local/standard"))
    args = p.parse_args()
    x, labels = map(
        np.array, zip(*samples(args.fonts, TRAIN, 811, 32, ALPHABET), *strokes())
    )
    x = x.astype(np.float32)
    y = np.eye(len(ALPHABET), dtype=np.float32)[labels]
    rng = np.random.default_rng(72)
    w = rng.normal(0, 0.08, (280, 160)).astype(np.float32)
    b = np.zeros(160, np.float32)
    v = rng.normal(0, 0.08, (160, len(ALPHABET))).astype(np.float32)
    c = np.zeros(len(ALPHABET), np.float32)
    params = [w, b, v, c]
    speed = [np.zeros_like(t) for t in params]
    for epoch in range(22):
        for idx in np.array_split(rng.permutation(len(x)), 66):
            batch = x[idx]
            hidden = np.maximum(batch @ w + b, 0)
            logits = hidden @ v + c
            probs = np.exp(logits - logits.max(1, keepdims=True))
            grad = (probs / probs.sum(1, keepdims=True) - y[idx]) / len(idx)
            dh = (grad @ v.T) * (hidden > 0)
            derivatives = [batch.T @ dh, dh.sum(0), hidden.T @ grad, grad.sum(0)]
            for param, buf, g in zip(params, speed, derivatives, strict=True):
                buf *= 0.9
                buf += g
                param -= (0.03 if epoch < 14 else 0.006) * buf
    export("ua_standard", [(w, b), (v, c)], ALPHABET, directory=args.out)
    path = args.out / "ua_standard.json"
    cfg = json.loads(path.read_bytes())
    cfg.update(
        size=[14, 20],
        decoder="ua_standard",
        source="training/train_ua_standard.py",
        training_fonts={f: FONTS[f] for f in TRAIN},
        train_count=len(x),
        seed=811,
        slots="LLDDDDLL",
        letter_count=len(LETTERS),
        extra="OpenCV Hershey Simplex and procedural flat-top threes",
        stroke_seed=803,
    )
    path.write_text(json.dumps(cfg, indent=2), encoding="utf8")
    net = ort.InferenceSession(
        str(args.out / cfg["file"]), providers=["CPUExecutionProvider"]
    )
    test, truth = map(
        np.array, zip(*samples(args.fonts, ["ibmplexsans"], 919, 12, ALPHABET))
    )
    pred = net.run(None, {"input": test.astype(np.float32)})[0]
    print(
        "Isolated glyphs without position constraints",
        int((pred.argmax(1) == truth).sum()),
        len(truth),
    )


if __name__ == "__main__":
    main()
