"""Joint center, box and corner detection. Training-only PyTorch, portable ONNX output."""

import argparse
import copy
import hashlib
import json
import time

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn
from torch.nn import functional as F

from platevision.detector import iou, nms
from platevision.types import Detection
from training.detector_data import CACHE, SIZE, prepare
from training.fit_corners import CREDIT

STEP = 8


def block(a, b, stride=1):
    """One convolution with normalization."""
    return nn.Sequential(
        nn.Conv2d(a, b, 3, stride, 1, bias=False), nn.BatchNorm2d(b), nn.SiLU()
    )


class Joint(nn.Module):
    """Fuse stride 8 and 16 features before predicting one center per cell."""

    def __init__(self):
        super().__init__()
        self.low = nn.Sequential(
            block(1, 12, 2), block(12, 24, 2), block(24, 32, 2), block(32, 32)
        )
        self.deep = nn.Sequential(block(32, 48, 2), block(48, 64), block(64, 64))
        self.head = nn.Sequential(block(96, 48), block(48, 32), nn.Conv2d(32, 13, 1))
        with torch.no_grad():
            self.head[-1].bias.zero_()
            self.head[-1].bias[0] = -3
            self.head[-1].bias[5:] = torch.tensor([-2, -2, 2, -2, 2, 2, -2, 2.0])

    def forward(self, x):
        """Produce center logits, offsets, log sizes and relative corners."""
        a = self.low(x)
        return self.head(torch.cat([a, F.interpolate(self.deep(a), scale_factor=2)], 1))


class Inference(nn.Module):
    """Decode peak scores and the strongest 48 boxes inside the ONNX graph."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        """Return N by 48 by 13 packed pixel coordinates."""
        raw = self.net(x)
        scores = raw[:, :1].sigmoid()
        peaks = scores * (scores == F.max_pool2d(scores, 3, 1, 1))
        prob, idx = peaks.flatten(1).topk(48, dim=1)
        p = (
            raw.flatten(2)
            .transpose(1, 2)
            .gather(1, idx.unsqueeze(-1).expand(-1, -1, 13))
        )
        width = raw.shape[-1]
        grid = torch.stack([idx % width, idx // width], 2).float()
        center = (grid + p[:, :, 1:3].sigmoid()) * STEP
        size = p[:, :, 3:5].clamp(-3, 3).exp() * torch.tensor(
            [32.0, 12.0], device=x.device
        )
        lo = center - size / 2
        corners = (
            lo.unsqueeze(2)
            + size.unsqueeze(2) * p[:, :, 5:].reshape(-1, 48, 4, 2).sigmoid()
        )
        return torch.cat([lo, lo + size, prob.unsqueeze(2), corners.flatten(2)], 2)


def splits(paths):
    """Reserve test and validation image hashes before training."""
    used = set()
    result = {}
    digest = hashlib.sha256()
    for name in ("test_wog", "val", "train"):
        result[name] = []
        for path in paths[name]:
            digest.update(path.read_bytes())
            with np.load(path) as d:
                keep = []
                images = d["images"]
                for i, key in enumerate(d["hashes"]):
                    pixel = hashlib.sha256(images[i]).digest()
                    if key in used or pixel in used:
                        continue
                    used.update([key, pixel])
                    keep.append(i)
                if keep:
                    result[name].append((path, keep))
    return result, digest.hexdigest()


def batches(files, rng=None):
    """Read one bounded block at a time, optionally flipping the full image."""
    for j in range(len(files)) if rng is None else rng.permutation(len(files)):
        path, keep = files[j]
        with np.load(path) as d:
            x = d["images"][keep]
            q = np.split(d["quads"], np.cumsum(d["counts"])[:-1])
            labels = [q[i].copy() for i in keep]
        if rng is not None:
            for i, pts in enumerate(labels):
                if rng.random() < 0.5:
                    x[i] = x[i, :, ::-1].copy()
                    pts[:, :, 0] = x.shape[-1] - 1 - pts[:, :, 0]
                    labels[i] = pts[:, [1, 0, 3, 2]]
        yield torch.from_numpy(x[:, None]).float() / 255, labels


def low_light(images):
    """Vary exposure, sensor noise and horizontal blur on selected training frames."""
    out = images.clone()
    ids = torch.rand(len(images)) < 0.35
    if ids.any():
        selected = images[ids]
        shape = (len(selected), 1, 1, 1)
        gamma = 1.15 + torch.rand(shape) * 0.95
        selected = selected.pow(gamma) * (0.45 + 0.55 * torch.rand(shape))
        selected += torch.randn_like(selected) * (0.005 + 0.025 * torch.rand(shape))
        out[ids] = selected.clamp(0, 1)
    blur = torch.rand(len(images)) < 0.12
    if blur.any():
        out[blur] = F.avg_pool2d(out[blur], (1, 5), stride=1, padding=(0, 2))
    return out


def objective(raw, groups):
    """Focal center loss and supervised geometry at occupied locations."""
    heat = torch.zeros_like(raw[:, 0])
    indices = []
    targets = []
    for i, points in enumerate(groups):
        for q in points:
            lo = q.min(0)
            size = q.max(0) - lo
            center = (lo + 0.5 * size) / STEP
            x, y = center.astype(int)
            if heat[i, y, x] == 1:
                continue
            heat[i, y, x] = 1
            indices.append([i, y, x])
            targets.append(
                np.r_[
                    center - [x, y],
                    np.log(size / [32, 12]),
                    ((q - lo) / size).flatten(),
                ]
            )
    logits = raw[:, 0]
    p = logits.sigmoid()
    loss = -(
        heat * (1 - p).square() * F.logsigmoid(logits)
        + (1 - heat) * p.square() * F.logsigmoid(-logits)
    ).sum() / max(1, len(indices))
    if indices:
        i, y, x = torch.tensor(indices).T
        pred = raw[i, :, y, x]
        target = torch.tensor(np.asarray(targets), dtype=torch.float32)
        loss = loss + 2 * F.smooth_l1_loss(
            pred[:, 1:3].sigmoid(), target[:, :2], beta=0.1
        )
        loss = loss + 3 * F.smooth_l1_loss(pred[:, 3:5], target[:, 2:4], beta=0.1)
        loss = loss + 5 * F.smooth_l1_loss(
            pred[:, 5:].sigmoid(), target[:, 4:], beta=0.05
        )
    return loss


@torch.no_grad()
def evaluate(run, files):
    """Match at IoU 0.5 with one-to-one assignment. Report errors on matches only."""
    tp = total = predicted = 0
    errors = []
    for x, groups in batches(files):
        for rows, labels in zip(run(x), groups, strict=True):
            total += len(labels)
            remaining = list(labels)
            candidates = nms(
                [
                    Detection(
                        tuple(row[:4].clip(0, x.shape[-1])),
                        float(row[4]),
                        row[5:].reshape(4, 2).tolist(),
                    )
                    for row in rows
                    if row[4] >= 0.4
                ],
                0.45,
            )
            predicted += len(candidates)
            for d in candidates:
                overlaps = [iou(d.bbox, np.r_[q.min(0), q.max(0)]) for q in remaining]
                if overlaps and max(overlaps) >= 0.5:
                    tp += 1
                    q = remaining.pop(int(np.argmax(overlaps)))
                    errors.append(
                        np.linalg.norm(
                            (q - d.corners) / np.ptp(q, axis=0), axis=1
                        ).mean()
                    )
    return {
        "labels": total,
        "predictions": predicted,
        "matches": tp,
        "f1": 2 * tp / max(1, total + predicted),
        "corner_error": float(np.mean(errors)) if errors else None,
    }


def main():
    """Train with epoch restart and select by validation F1."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--v2", action="store_true")
    args = parser.parse_args()
    pilot = args.pilot
    side = 512 if args.v2 else SIZE
    cache = CACHE.with_name("detection-v2") if args.v2 else CACHE
    parent = CACHE / "full" / "state.pt"
    if args.v2 and not parent.exists():
        raise FileNotFoundError(parent)
    torch.set_num_threads(2)
    torch.manual_seed(83)
    files, key = splits(prepare(pilot, size=side, cache=cache))
    out = cache / ("pilot" if pilot else "full")
    out.mkdir(exist_ok=True)
    (out / "ATTRIBUTION.txt").write_text(CREDIT, encoding="utf8")
    model = Joint()
    infer = Inference(model)
    opt = torch.optim.AdamW(model.parameters(), lr=0.00035 if args.v2 else 0.002)
    epochs = (2 if pilot else 12) if args.v2 else (16 if pilot else 30)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00008)
    first = epoch_best = 0
    high = -1
    best = None
    checkpoint = out / "state.pt"
    if args.v2:
        parent_hash = hashlib.sha256(parent.read_bytes()).hexdigest()
        key = hashlib.sha256((key + parent_hash).encode()).hexdigest()
        if not checkpoint.exists():
            model.load_state_dict(
                torch.load(parent, map_location="cpu", weights_only=True)["selection"][
                    3
                ]
            )
            infer.eval()
            high = evaluate(lambda x: infer(x).numpy(), files["val"])["f1"]
            best = copy.deepcopy(model.state_dict())
            print("Initial 512 validation F1", high, flush=True)
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["key"] != key:
            raise ValueError("Cache changed")
        first, epoch_best, high, best = state["selection"]
        model.load_state_dict(state["weights"])
        opt.load_state_dict(state["opt"])
        schedule.load_state_dict(state["schedule"])
    counts = {s: sum(len(k) for _, k in items) for s, items in files.items()}
    print("Frames", counts, "resume", first, flush=True)
    for e in range(first, epochs):
        torch.manual_seed(83 + e)
        start = time.monotonic()
        model.train()
        for step, (x, labels) in enumerate(
            batches(files["train"], np.random.default_rng(83 + e)), 1
        ):
            if step % 100 == 0:
                left = (
                    (len(files["train"]) * (epochs - e) - step)
                    * (time.monotonic() - start)
                    / step
                )
                print(
                    "Epoch",
                    e + 1,
                    "batch",
                    step,
                    "/",
                    len(files["train"]),
                    "remaining training minutes (excluding validation)",
                    round(left / 60),
                    flush=True,
                )
            loss = objective(model(low_light(x) if args.v2 else x), labels)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        schedule.step()
        infer.eval()
        metric = evaluate(lambda x: infer(x).numpy(), files["val"])
        if metric["f1"] > high or (not args.v2 and metric["f1"] == high):
            best, high, epoch_best = (
                copy.deepcopy(model.state_dict()),
                metric["f1"],
                e + 1,
            )
        tmp = out / "tmp.pt"
        torch.save(
            {
                "selection": (e + 1, epoch_best, high, best),
                "weights": model.state_dict(),
                "opt": opt.state_dict(),
                "schedule": schedule.state_dict(),
                "key": key,
            },
            tmp,
        )
        tmp.replace(checkpoint)
        print(
            e + 1,
            epochs,
            "F1",
            round(metric["f1"], 3),
            "best",
            epoch_best,
            "seconds",
            round(time.monotonic() - start, 1),
            flush=True,
        )
    model.load_state_dict(best)
    infer.eval()
    path = out / "detector.onnx"
    torch.onnx.export(
        infer,
        torch.zeros(2, 1, side, side),
        path,
        opset_version=17,
        dynamo=False,
        input_names=["image"],
        output_names=["detections"],
        dynamic_axes={"image": {0: "N"}, "detections": {0: "N"}},
    )
    onnx.checker.check_model(str(path))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])

    def run(x):
        return session.run(None, {"image": x.numpy()})[0]

    assert run(torch.zeros(1, 1, side, side)).shape == (1, 48, 13)
    sample = next(batches(files["val"]))[0][:4]
    with torch.no_grad():
        reference = infer(sample).numpy()
    actual = run(sample)
    np.testing.assert_allclose(actual[:, :, 4], reference[:, :, 4], atol=1e-4)
    positive = reference[:, :, 4] >= 0.4
    if positive.any():
        np.testing.assert_allclose(actual[positive], reference[positive], atol=0.01)
    report = {s: evaluate(run, files[s]) for s in ("val", "test_wog")}
    cfg = {
        "file": path.name,
        "schema": 1,
        "version": "1",
        "source": "training/train_detector.py",
        "license": "Local experiment, review before distribution",
        "dataset": CREDIT,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "cache_sha256": key,
        "best_epoch": epoch_best,
        "pilot": pilot,
        "input": "image",
        "outputs": ["detections"],
        "format": "xyxy_score_tl_tr_br_bl",
        "decoder": "end2end",
        "layout": "NCHW",
        "size": [side, side],
        "parent_sha256": parent_hash if args.v2 else None,
        "low_light_aug": args.v2,
        "color": "GRAY",
        "scale": 1 / 255,
        "alphabet": "",
        "frames": counts,
        "seed": 83,
    }
    (out / "detector.json").write_text(json.dumps(cfg, indent=2), encoding="utf8")
    (out / "result.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(report)


if __name__ == "__main__":
    main()
