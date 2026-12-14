"""Fit a compact Ukrainian glyph reader on two fonts and test on a third."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import ImageFont

from training.export_onnx import export

LETTERS = "АБВГҐДЕЄЖЗИІЇЙКЛМНОПРСТУФХЦЧШЩЬЮЯ"
FONTS = {
    "notosans": "bfb7bb691513f12e734dc346c03a03f784912432d7e3fa8e56efcf906fe86b3d",
    "ptsans": "9cc831490532009bae2b3ce0d39c62adfc889060beb421593bfd9d2396d0f10a",
    "oswald": "5b38c246e255a12f5712d640d56bcced0472466fc68983d2d0410ec0457c2817",
    "roboto": "d7598e12c5dbef095ff8272cfc55da0250bd07fbdecbac8a530b9b277872a134",
    "ibmplexsans": "3b031aa4216174205bd8471f88a49b91f093169e9e87bd5262242bc5967fe2e3",
}


def samples(root, names, seed, repeats, alphabet=LETTERS):
    """Yield normalized isolated glyphs with shear, blur and weight variation."""
    rng = np.random.default_rng(seed)
    for name in names:
        path = root / (name + ".ttf")
        if hashlib.sha256(path.read_bytes()).hexdigest() != FONTS[name]:
            raise ValueError(name)
        for weight in [350, 450, 550, 650]:
            font = ImageFont.truetype(str(path), 72)
            font.set_variation_by_axes(
                [weight] + [85] * (len(font.get_variation_axes()) - 1)
            )
            for i, char in enumerate(alphabet):
                mask = font.getmask(char, "L")
                a = np.array(mask, dtype=np.uint8).reshape(mask.size[::-1])
                for _ in range(repeats):
                    dx, dy = rng.uniform(-0.16, 0.16, 2)
                    b = cv2.warpAffine(
                        a, np.float32([[1, dx, 20], [dy, 1, 20]]), (144, 144)
                    )
                    b = cv2.GaussianBlur(b, (7, 7), rng.uniform(0.4, 2))
                    b = (b > rng.integers(62, 181)).astype(np.uint8) * 255
                    x, y, w, h = cv2.boundingRect(b)
                    yield (
                        cv2.resize(
                            b[y : y + h, x : x + w],
                            (14, 20),
                            interpolation=cv2.INTER_AREA,
                        ).flatten()
                        / 255,
                        i,
                    )


def main():
    """Train on generated characters only and record holdout accuracy."""
    p = argparse.ArgumentParser()
    p.add_argument("--fonts", type=Path, default=Path("local/fonts"))
    p.add_argument("--out", type=Path, default=Path("local/ua_model"))
    p.add_argument("--mixed", action="store_true")
    args = p.parse_args()
    alphabet = LETTERS + ("0123456789" if args.mixed else "")
    name = "ua_mixed" if args.mixed else "ua_letters"
    train = ["oswald", "roboto"]
    if args.mixed:
        train.append("notosans")
    x, ids = map(np.array, zip(*samples(args.fonts, train, 317, 24, alphabet)))
    y = np.eye(len(alphabet))[ids]
    w = np.random.default_rng(201).normal(0, 0.06, (280, 512))
    b = -x.mean(0) @ w
    a = np.maximum(x @ w + b, 0)
    beta = np.linalg.solve(a.T @ a + 0.1 * np.eye(512), a.T @ (y - y.mean(0)))
    export(name, [(w, b), (beta * 20, y.mean(0) * 20)], alphabet, directory=args.out)
    path = args.out / (name + ".json")
    cfg = json.loads(path.read_bytes())
    cfg.update(
        size=[14, 20],
        decoder="glyph",
        source="training/train_cyrillic.py",
        training_fonts={name: FONTS[name] for name in train},
        train_count=len(ids),
        seed=317,
    )
    path.write_text(json.dumps(cfg, indent=2), encoding="utf8")
    import onnxruntime as ort

    session = ort.InferenceSession(
        str(args.out / cfg["file"]), providers=["CPUExecutionProvider"]
    )
    test, truth = map(
        np.array, zip(*samples(args.fonts, ["ibmplexsans"], 909, 10, alphabet))
    )
    pred = session.run(None, {"input": test.astype(np.float32)})[0]
    print(
        "Isolated synthetic IBM Plex Sans",
        int((pred.argmax(1) == truth).sum()),
        len(truth),
    )


if __name__ == "__main__":
    main()
