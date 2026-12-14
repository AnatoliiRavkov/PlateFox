"""Short CPU training run for a full-row convolutional OCR model."""

import argparse
import hashlib
import json
import random
from pathlib import Path

import cv2
import numpy as np
from PIL import ImageFont

from training.generate import LETTERS, number
from training.train_cyrillic import FONTS

ABC = LETTERS + "0123456789"
FACES = ["oswald", "roboto", "notosans"]
SEED = 18379


def labels(count):
    """Generate the exact training order for overlap checks."""
    rng = random.Random(SEED)
    seen = set()
    while len(seen) < count:
        text = number(rng)
        if text not in seen:
            seen.add(text)
            yield text


def fonts(root):
    """Rasterize pinned training fonts with two weights."""
    for name in FACES:
        path = root / (name + ".ttf")
        if hashlib.sha256(path.read_bytes()).hexdigest() != FONTS[name]:
            raise ValueError(name)
        for weight in [430, 600]:
            font = ImageFont.truetype(str(path), 78)
            font.set_variation_by_axes(
                [weight] + [88] * (len(font.get_variation_axes()) - 1)
            )
            face = {}
            for ch in ABC:
                mask = font.getmask(ch, "L")
                a = np.uint8(mask).reshape(mask.size[::-1])
                x, y, w, h = cv2.boundingRect(a)
                face[ch] = a[y : y + h, x : x + w]
            yield face
    for thickness in (6, 9):
        face = {}
        for char in ABC:
            a = np.zeros((110, 110), np.uint8)
            cv2.putText(
                a,
                char,
                (20, 85),
                cv2.FONT_HERSHEY_SIMPLEX,
                3,
                255,
                thickness,
                cv2.LINE_AA,
            )
            if char == "1":
                cv2.line(a, (30, 85), (70, 85), 255, thickness)
            if char == "3":
                a.fill(0)
                cv2.polylines(
                    a,
                    [np.int32([[32, 24], [77, 24], [48, 51], [56, 51]])],
                    False,
                    255,
                    thickness,
                )
                cv2.ellipse(a, (56, 70), (24, 19), 0, -90, 150, 255, thickness)
            x, y, w, h = cv2.boundingRect(a)
            face[char] = a[y : y + h, x : x + w]
        yield face


def render(text, faces, rng):
    """Synthesize a whole light plate interior after approximate rectification."""
    face = rng.choice(faces)
    plate = np.zeros((72, 384), np.uint8)
    spacing = rng.choice([0, 0, 3, 5, 8, 10])
    pitch = 48 - spacing * 0.32
    shift = rng.randint(-7, 7)
    for i, ch in enumerate(text):
        w = rng.randint(27, 37) if ch != "I" else rng.randint(6, 12)
        h = rng.randint(47, 61)
        x = (
            round(192 + (i - 3.5) * pitch)
            + shift
            - w // 2
            + rng.randint(-3, 3)
            + (spacing if i >= 6 else -spacing if i < 2 else 0)
        )
        y = (72 - h) // 2 + rng.randint(-3, 3)
        x = max(0, min(x, 384 - w))
        patch = cv2.resize(face[ch], (w, h), interpolation=cv2.INTER_AREA)
        if ch == "1" and rng.random() < 0.5:
            patch[-rng.randint(4, 7) :] = 255
        plate[y : y + h, x : x + w] = patch
    if rng.random() < 0.35:
        for _ in range(6):
            cv2.circle(
                plate,
                (rng.randrange(384), rng.randrange(72)),
                rng.randint(1, 5),
                rng.randrange(255),
                -1,
            )
    slant = rng.uniform(-12, 12)
    dst = np.float32([[0, 0], [383, 0], [383, 71], [0, 71]])
    offsets = np.float32(
        [[rng.uniform(-6, 6) + s * slant, rng.uniform(-9, 9)] for s in [-1, -1, 1, 1]]
    )
    plate = cv2.warpPerspective(
        plate, cv2.getPerspectiveTransform(dst, dst + offsets), (384, 72)
    )
    if rng.random() < 0.4:
        plate = cv2.GaussianBlur(plate, (11, 11), rng.uniform(0.8, 3.5))
    return cv2.resize(plate, (128, 24), interpolation=cv2.INTER_AREA)


def fit(images, targets, initial=None, epochs=18, rate=None, seed=SEED):
    """Train shared overlapping convolution kernels via matrix multiplication."""
    rng = np.random.default_rng(seed)
    x = np.pad(images, ((0, 0), (0, 0), (4, 4)))
    patches = np.lib.stride_tricks.sliding_window_view(x, 24, axis=2)[:, :, ::16, :]
    x = patches.transpose(0, 2, 1, 3).reshape(-1, 576).astype(np.float32) / 255
    y = np.eye(len(ABC), dtype=np.float32)[targets.flatten()]
    w = rng.normal(0, 0.05, (576, 160)).astype(np.float32)
    b = np.zeros(160, np.float32)
    v = rng.normal(0, 0.08, (160, len(ABC))).astype(np.float32)
    c = np.zeros(len(ABC), np.float32)
    params = [w, b, v, c]
    if initial is not None:
        params = initial
        w, b, v, c = params
    velocity = [np.zeros_like(t) for t in params]
    for epoch in range(epochs):
        for ids in np.array_split(rng.permutation(len(x)), max(1, len(x) // 256)):
            batch = x[ids]
            act = np.maximum(batch @ w + b, 0)
            logits = act @ v + c
            p = np.exp(logits - logits.max(1, keepdims=True))
            grad = (p / p.sum(1, keepdims=True) - y[ids]) / len(ids)
            hidden = (grad @ v.T) * (act > 0)
            for t, buf, g in zip(
                params,
                velocity,
                [batch.T @ hidden, hidden.sum(0), act.T @ grad, grad.sum(0)],
                strict=True,
            ):
                buf *= 0.9
                buf += g
                t -= (
                    rate if rate is not None else (0.035 if epoch < 14 else 0.007)
                ) * buf
    return params


def export(output, params, images, texts):
    """Check ONNX against the training forward pass and write pinned metadata."""
    import onnx
    import onnxruntime as ort
    from onnx import TensorProto, helper, numpy_helper

    w, b, v, c = params
    output.mkdir(exist_ok=True, parents=True)
    path = output / "ua_sequence.onnx"
    mask = np.zeros((1, 8, len(ABC)), np.float32)
    for i, slot in enumerate("LLDDDDLL"):
        mask[0, i, (np.arange(len(ABC)) < len(LETTERS)) != (slot == "L")] = -100
    arrays = {
        "kernel": w.T.reshape(160, 1, 24, 24),
        "bias": b,
        "head": v.T[:, :, None, None],
        "offset": c,
        "mask": mask,
    }
    node = helper.make_node
    ops = [
        node(
            "Conv",
            ["image", "kernel", "bias"],
            ["features"],
            pads=[0, 4, 0, 4],
            strides=[1, 16],
        ),
        node("Relu", ["features"], ["act"]),
        node("Conv", ["act", "head", "offset"], ["raw"]),
        node("Transpose", ["raw"], ["nhwc"], perm=[0, 2, 3, 1]),
        node("Flatten", ["nhwc"], ["flat"], axis=2),
        node("Reshape", ["flat", "shape"], ["logits"]),
        node("Add", ["logits", "mask"], ["allowed"]),
        node("Softmax", ["allowed"], ["prob"], axis=2),
    ]
    arrays["shape"] = np.int64([-1, 8, len(ABC)])
    info = helper.make_tensor_value_info
    graph = helper.make_graph(
        ops,
        "ua_sequence",
        [info("image", TensorProto.FLOAT, ["N", 1, 24, 128])],
        [info("prob", TensorProto.FLOAT, ["N", 8, len(ABC)])],
        [numpy_helper.from_array(a, k) for k, a in arrays.items()],
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8
    )
    onnx.checker.check_model(model)
    onnx.save(model, path)
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    test = images[:3].astype(np.float32) / 255
    actual = session.run(None, {"image": test[:, None]})[0]
    padded = np.pad(test, ((0, 0), (0, 0), (4, 4)))
    windows = np.stack(
        [padded[:, :, i : i + 24].reshape(3, -1) for i in range(0, 128, 16)], axis=1
    )
    z = np.maximum(windows @ w + b, 0) @ v + c + mask
    p = np.exp(z - z.max(2, keepdims=True))
    np.testing.assert_allclose(actual, p / p.sum(2, keepdims=True), atol=2e-5)
    cfg = {
        "version": "1",
        "schema": 1,
        "source": "training/train_sequence.py",
        "license": "MIT",
        "file": path.name,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "size": [128, 24],
        "layout": "NCHW",
        "color": "GRAY",
        "scale": 1 / 255,
        "input": "image",
        "outputs": ["prob"],
        "format": "probabilities",
        "decoder": "ua_sequence",
        "alphabet": ABC,
        "slots": "LLDDDDLL",
        "train_count": len(texts),
        "seed": SEED,
        "labels_sha256": hashlib.sha256("\n".join(texts).encode()).hexdigest(),
        "training_fonts": {name: FONTS[name] for name in FACES},
        "extra": "Hershey Simplex and procedural strokes",
    }
    path.with_suffix(".json").write_text(json.dumps(cfg, indent=2), encoding="utf8")
    print("Verified", path, path.stat().st_size)


def main():
    """Train a small model locally without changing packaged files."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--fonts", type=Path, default=Path("local/fonts"))
    parser.add_argument("--out", type=Path, default=Path("local/sequence"))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    faces = list(fonts(args.fonts))
    rng = random.Random(SEED)
    texts = list(labels(8192))
    images = np.stack([render(t, faces, rng) for t in texts])
    targets = np.array([[ABC.index(c) for c in t] for t in texts])
    export(args.out, fit(images, targets), images, texts)


if __name__ == "__main__":
    main()
