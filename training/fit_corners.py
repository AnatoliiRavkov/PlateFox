"""Train a small residual corner regressor on verified real annotation crops."""

import argparse
import copy
import hashlib
import json

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn

from training.corner_data import PIN, ROOT, URL, prepare

CREDIT = (
    "AUTO.RIA Numberplate Dataset. Copyright 2018-2025 ARS Online OU, low-light contribution by Oleksandr Reikin (WOG). CC BY 4.0 https://creativecommons.org/licenses/by/4.0/ . Grayscale crops and transformed annotations. "
    + URL
)
BOX = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])


def load(files):
    """Reserve evaluation hashes first, including grayscale crop hashes."""
    used = set()
    sets = {}
    digest = hashlib.sha256()
    for split in ("test_wog", "val", "train"):
        xs, ys = [], []
        here = set()
        for path in files[split]:
            with np.load(path) as d:
                for x, y, key in zip(d["x"], d["y"], d["sha"], strict=True):
                    pixel = hashlib.sha256(x).digest()
                    if key in used or pixel in used or pixel in here:
                        continue
                    here.update((key, pixel))
                    digest.update(split.encode() + pixel + y.tobytes())
                    xs.append(x)
                    ys.append(y)
        if not xs:
            raise ValueError("No labeled crops for " + split)
        used.update(here)
        sets[split] = (
            torch.tensor(np.stack(xs)[:, None], dtype=torch.float32) / 255,
            torch.tensor(np.stack(ys), dtype=torch.float32),
        )
    return sets, digest.hexdigest()


def model():
    """Regress TL TR BR BL coordinates on the full detector crop."""
    layers = []
    c = 1
    for n in [12, 24, 32, 48]:
        layers.extend(
            [nn.Conv2d(c, n, 3, 2, 1, bias=False), nn.BatchNorm2d(n), nn.ReLU()]
        )
        c = n
    return nn.Sequential(
        *layers,
        nn.Flatten(),
        nn.Linear(48 * 3 * 6, 64),
        nn.ReLU(),
        nn.Linear(64, 8),
        nn.Sigmoid(),
        nn.Unflatten(1, (4, 2)),
    )


def error(pred, truth):
    """Mean Euclidean distance in unit crop coordinates, lower is better."""
    return float(np.linalg.norm(pred - truth, axis=-1).mean())


def main():
    """Select on validation only and verify dynamic-batch ONNX predictions."""
    p = argparse.ArgumentParser()
    p.add_argument("--pilot", action="store_true")
    pilot = p.parse_args().pilot
    data, key = load(prepare(pilot))
    folder = ROOT / ("pilot" if pilot else "full")
    folder.mkdir(exist_ok=True)
    (folder / "ATTRIBUTION.txt").write_text(CREDIT, encoding="utf8")
    torch.set_num_threads(2)
    torch.manual_seed(298)
    net = model()
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    epochs = 48 if pilot else 30
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00008)
    state = folder / "state.pt"
    first = best_epoch = 0
    best_loss = float("inf")
    best = None
    if state.exists():
        saved = torch.load(state, map_location="cpu", weights_only=True)
        if saved["digest"] != key:
            raise ValueError("Dataset changed")
        first, best_epoch, best_loss, best = saved["selection"]
        net.load_state_dict(saved["model"])
        opt.load_state_dict(saved["opt"])
        schedule.load_state_dict(saved["schedule"])
    x, y = data["train"]
    vx, vy = data["val"]
    print("Train", len(x), "resume", first, flush=True)
    for epoch in range(first, epochs):
        torch.manual_seed(298 + epoch)
        net.train()
        for ids in torch.randperm(len(x)).split(64):
            a, b = x[ids], y[ids]
            flip = torch.rand(len(ids)) < 0.5
            a[flip] = a[flip].flip(-1)
            b[flip] = b[flip][:, [1, 0, 3, 2]]
            b[flip, :, 0] = 1 - b[flip, :, 0]
            a = (
                a * (0.75 + 0.5 * torch.rand(len(ids), 1, 1, 1))
                + 0.02 * torch.randn_like(a)
            ).clamp(0, 1)
            loss = nn.functional.smooth_l1_loss(net(a), b, beta=0.04)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        schedule.step()
        net.eval()
        with torch.no_grad():
            val = error(torch.cat([net(t) for t in vx.split(64)]).numpy(), vy.numpy())
        if val < best_loss:
            best_loss, best_epoch, best = (
                val,
                epoch + 1,
                copy.deepcopy(net.state_dict()),
            )
        tmp = folder / "tmp.pt"
        torch.save(
            {
                "digest": key,
                "model": net.state_dict(),
                "opt": opt.state_dict(),
                "schedule": schedule.state_dict(),
                "selection": (epoch + 1, best_epoch, best_loss, best),
            },
            tmp,
        )
        tmp.replace(state)
        print(epoch + 1, epochs, "val", round(val, 4), "best", best_epoch, flush=True)
    net.load_state_dict(best)
    net.eval()
    path = folder / "corners.onnx"
    torch.onnx.export(
        net,
        vx[:2],
        path,
        opset_version=17,
        dynamo=False,
        input_names=["image"],
        output_names=["points"],
        dynamic_axes={"image": {0: "N"}, "points": {0: "N"}},
    )
    onnx.checker.check_model(str(path))
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    report = {}
    for split in ("val", "test_wog"):
        a, b = data[split]
        pred = np.concatenate(
            [session.run(None, {"image": v.numpy()})[0] for v in a.split(64)]
        )
        np.testing.assert_allclose(pred[:3], net(a[:3]).detach().numpy(), atol=1e-5)
        report[split] = {
            "count": len(a),
            "bbox": error(BOX, b.numpy()),
            "cnn": error(pred, b.numpy()),
        }
    cfg = {
        "file": path.name,
        "schema": 1,
        "version": "1",
        "source": "training/fit_corners.py",
        "license": "Local research, review before redistribution",
        "dataset": CREDIT,
        "index_sha256": PIN,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "cache_sha256": key,
        "seed": 298,
        "train_count": len(x),
        "best_epoch": best_epoch,
        "pilot": pilot,
        "input": "image",
        "outputs": ["points"],
        "format": "normalized_xy",
        "decoder": "corners",
        "layout": "NCHW",
        "size": [96, 48],
        "color": "GRAY",
        "scale": 1 / 255,
        "alphabet": "",
    }
    (folder / "corners.json").write_text(json.dumps(cfg, indent=2), encoding="utf8")
    (folder / "result.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(report)


if __name__ == "__main__":
    main()
