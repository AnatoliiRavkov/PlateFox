"""Fit two small extreme learning machines with ridge regression."""
import argparse
import random
from string import ascii_uppercase, digits

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from platevision.preprocessing import glyphs, plate_features
from training.export_onnx import export
from training.generate import render, number


def train(name, samples, labels, alphabet, hidden, int8_dir):
    """Fit random ReLU features and supervised output layer."""
    x = np.stack(samples).astype(float)
    y = np.eye(len(alphabet))[labels]
    rng = np.random.default_rng(412)
    weights = rng.normal(size=(x.shape[1], hidden))/np.sqrt(x.shape[1])
    bias = -x.mean(0)@weights
    a = np.maximum(0, x@weights+bias)
    beta = np.linalg.solve(a.T@a+.06*np.eye(hidden), a.T@(y-y.mean(0)))
    export(name, [(weights, bias), (beta*16, y.mean(0)*16)], alphabet,
           int8=bool(int8_dir),directory=int8_dir)


def main():
    """Fit both models on synthetic positives and distractors."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--int8-dir",help="Output directory for weight-only INT8 models")
    args = parser.parse_args()
    rng = random.Random(713)
    alphabet = digits+ascii_uppercase
    chars, ids, regions, targets = [], [], [], []
    for i in range(650):
        text = number(rng) if i%2 else "".join(rng.choices(alphabet, k=8))
        width = rng.randint(140, 500)
        im = render(text, rng).resize((width, round(width*.215)))
        im = im.filter(ImageFilter.GaussianBlur(rng.random()*.8))
        full = im
        im = im.crop((round(width*.079), 0, width, im.height))
        parts = glyphs(im)
        if len(parts) == len(text):
            chars.extend(parts)
            ids.extend(alphabet.index(c) for c in text)
        neg = Image.new("L", im.size, rng.randint(165, 255))
        draw = ImageDraw.Draw(neg)
        for _ in range(rng.randrange(20)):
            x, y = rng.randrange(width), rng.randrange(im.height)
            draw.rectangle((x,y,x+rng.randrange(30),y+rng.randrange(60)),rng.randrange(150))
        regions.extend([plate_features(full), plate_features(im), plate_features(neg),
                        plate_features(neg.transpose(Image.Transpose.FLIP_TOP_BOTTOM))])
        targets.extend([1,1,0,0])
    print(len(chars), "glyph samples", len(targets), "regions")
    train("region", regions, targets, "01", 96,args.int8_dir)
    train("glyph", chars, ids, alphabet, 512,args.int8_dir)


if __name__ == "__main__":
    main()
