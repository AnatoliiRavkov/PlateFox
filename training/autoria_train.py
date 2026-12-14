"""Offline-resumable fine tuning on licensed AUTO.RIA standard Ukrainian crops."""

import argparse
import hashlib
import io
import json
import re
import time

import cv2
import numpy as np
import onnx
from PIL import Image

from platevision.model_manager import BUILTIN
from platevision.standard import sequence_tensor
from training.autoria_sample import PIN, ROOT, URL, blocks, directory
from training.train_sequence import ABC, export, fit

CREDIT = (
    "AUTO.RIA Numberplate OCR UA Dataset, Copyright 2018-2025 ARS Online OU. CC BY 4.0 https://creativecommons.org/licenses/by/4.0/ . Filtered, rectified and used for fine tuning. "
    + URL
)


def prepare(folder, counts):
    """Reserve evaluation labels and hashes before admitting training samples."""
    files = {s: [] for s in counts}
    blocked = set()
    with directory() as archive:
        for split, count in counts.items():
            for first, pairs in blocks(archive, split, count):
                path = folder / f"{split}-{first}.npz"
                files[split].append(path)
                if path.exists():
                    with np.load(path) as a:
                        blocked.update(a["texts"].tolist())
                        blocked.update(a["hashes"].tolist())
                    continue
                xs, ts, hs = [], [], []
                for ann, raw in pairs:
                    label = json.loads(ann)["description"].strip().upper()
                    digest = hashlib.sha256(raw).hexdigest()
                    if (
                        not re.fullmatch(
                            "[ABCEHIKMOPTX]{2}[0-9]{4}[ABCEHIKMOPTX]{2}", label
                        )
                        or label in blocked
                        or digest in blocked
                    ):
                        continue
                    with Image.open(io.BytesIO(raw)) as image:
                        x = sequence_tensor(image.convert("RGB"))
                    if x is None:
                        continue
                    blocked.update((label, digest))
                    xs.append(np.rint(x[0] * 255).astype(np.uint8))
                    ts.append(label)
                    hs.append(digest)
                tmp = path.with_suffix(".tmp.npz")
                np.savez(tmp, images=np.asarray(xs), texts=ts, hashes=hs)
                tmp.replace(path)
                print(
                    split,
                    min(first + 512, count),
                    "/",
                    count,
                    "accepted",
                    len(ts),
                    flush=True,
                )
    return files


def initial():
    """Load the distributed synthetic CNN and verify provenance."""
    path = BUILTIN / "ua_sequence.onnx"
    meta = json.loads(path.with_suffix(".json").read_bytes())
    if hashlib.sha256(path.read_bytes()).hexdigest() != meta["sha256"]:
        raise ValueError("Unexpected initial weights")
    data = {
        i.name: onnx.numpy_helper.to_array(i).copy()
        for i in onnx.load(path).graph.initializer
    }
    return [
        data["kernel"].reshape(160, -1).T.copy(),
        data["bias"],
        data["head"][:, :, 0, 0].T.copy(),
        data["offset"],
    ], meta["sha256"]


def score(params, paths):
    """Single alignment exact matches on retained crops without confidence filtering."""
    w, b, v, c = params
    exact = n = 0
    for path in paths:
        with np.load(path) as data:
            if not len(data["texts"]):
                continue
            im = np.pad(
                data["images"].astype(np.float32) / 255, ((0, 0), (0, 0), (4, 4))
            )
            logits = []
            for i in range(8):
                x = im[:, :, 16 * i : 16 * i + 24].reshape(len(im), -1)
                p = np.maximum(x @ w + b, 0) @ v + c
                if 2 <= i < 6:
                    p[:, :12] = -np.inf
                else:
                    p[:, 12:] = -np.inf
                logits.append(p.argmax(1))
            for ids, label in zip(np.stack(logits, 1), data["texts"], strict=True):
                exact += int("".join(ABC[j] for j in ids) == label)
                n += 1
    if not n:
        raise ValueError("Empty evaluation set")
    return [exact, n]


def main():
    """Save current and best checkpoints after every epoch."""
    p = argparse.ArgumentParser()
    p.add_argument("--pilot", action="store_true")
    pilot = p.parse_args().pilot
    cv2.setNumThreads(1)
    start = time.monotonic()
    folder = ROOT / ("pilot" if pilot else "full")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "ATTRIBUTION.txt").write_text(CREDIT, encoding="utf8")
    counts = (
        {"val": 96, "train": 512}
        if pilot
        else {"test": 2453, "val": 2302, "train": 123266}
    )
    files = prepare(folder, counts)
    params, parent = initial()
    baseline = score(params, files["val"])
    report = {"baseline_val": baseline}
    if not pilot:
        report["baseline_test"] = score(params, files["test"])
    print(report, flush=True)
    best = [t.copy() for t in params]
    best_score = baseline[0]
    epoch0 = best_epoch = 0
    checkpoint = folder / "checkpoint.npz"
    if checkpoint.exists():
        with np.load(checkpoint) as ck:
            if str(ck["parent"]) != parent:
                raise ValueError("Initial model changed")
            epoch0, best_score, best_epoch = map(int, ck["state"])
            params = [ck[f"arr_{i}"] for i in range(4)]
            best = [ck[f"arr_{i}"] for i in range(4, 8)]
    epochs = 3 if pilot else 8
    for e in range(epoch0, epochs):
        rng = np.random.default_rng(723 + e)
        for path in rng.permutation(files["train"]):
            with np.load(str(path)) as data:
                if not len(data["texts"]):
                    continue
                y = np.array([[ABC.index(c) for c in t] for t in data["texts"]])
                fit(
                    data["images"],
                    y,
                    initial=params,
                    epochs=1,
                    rate=0.003 if e < 5 else 0.001,
                    seed=int(rng.integers(2**31)),
                )
        current = score(params, files["val"])
        if current[0] > best_score:
            best_score, best_epoch = current[0], e + 1
            best = [t.copy() for t in params]
        tmp = folder / "new.npz"
        np.savez(
            tmp, *params, *best, parent=parent, state=[e + 1, best_score, best_epoch]
        )
        tmp.replace(checkpoint)
        print(
            "epoch",
            e + 1,
            "/",
            epochs,
            "val",
            current,
            "seconds",
            round(time.monotonic() - start, 1),
            flush=True,
        )
    report.update(best_epoch=best_epoch, best_val=score(best, files["val"]))
    if not pilot:
        report["best_test"] = score(best, files["test"])
    texts = []
    sample = None
    for path in files["train"]:
        with np.load(path) as data:
            texts.extend(data["texts"].tolist())
            if sample is None and len(data["images"]) >= 3:
                sample = data["images"][:3]
    if sample is None:
        raise ValueError("Insufficient samples")
    report["train_count"] = len(texts)
    target = folder / "best"
    export(target, best, sample, texts)
    manifest = target / "ua_sequence.json"
    cfg = json.loads(manifest.read_bytes())
    cfg.update(
        source="training/autoria_train.py",
        parent_sha256=parent,
        dataset=CREDIT,
        index_sha256=PIN,
        best_epoch=best_epoch,
        seed=723,
        license="Local experiment, review before distribution",
    )
    manifest.write_text(json.dumps(cfg, indent=2), encoding="utf8")
    (folder / "result.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(report, flush=True)


if __name__ == "__main__":
    main()
