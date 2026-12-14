"""Train an eight-position Ukrainian reader from cached AUTO.RIA crops."""

import argparse
import copy
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn

from training.autoria_train import CREDIT
from training.train_sequence import ABC

ROOT = Path("local/autoria/full")
BATCH = 96


class Reader(nn.Module):
    """Encode the full row, keeping eight horizontal positions."""

    def __init__(self):
        super().__init__()
        layers = []
        channels = 1
        for out, stride in [(16, 2), (24, 2), (40, 2), (64, 1), (64, 1)]:
            layers.extend(
                [
                    nn.Conv2d(channels, out, 3, stride, 1, bias=False),
                    nn.BatchNorm2d(out),
                    nn.ReLU(),
                ]
            )
            channels = out
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(
            nn.Conv2d(64, 96, (3, 4), (1, 2), (0, 1)),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Conv2d(96, len(ABC), 1),
        )
        letters = torch.arange(len(ABC)) < 12
        slots = torch.tensor([True, True, False, False, False, False, True, True])
        self.register_buffer(
            "mask", (slots[:, None] != letters[None, :]).float() * -100
        )

    def forward(self, x):
        """Get eight categorical logits per row."""
        return self.head(self.features(x)).squeeze(2).transpose(1, 2) + self.mask


class Context(nn.Module):
    """Refine horizontal context with an initially neutral residual path."""

    def __init__(self):
        super().__init__()
        self.branch = nn.Sequential(
            nn.Conv2d(64, 48, 1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(),
            nn.Conv2d(48, 48, (1, 5), padding=(0, 2), bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(),
            nn.Conv2d(48, 64, 1, bias=False),
        )
        nn.init.zeros_(self.branch[-1].weight)

    def forward(self, x):
        """Preserve parent features while learning corrections."""
        return x + self.branch(x)


def load(pilot, extras=()):
    """Validate split disjointness and retain only compact uint8 arrays."""
    seen = set()
    splits = {}
    fingerprint = hashlib.sha256()
    for name in ["train", "val", "test"]:
        images, labels = [], []
        for file in sorted(ROOT.glob(name + "-*.npz")):
            with np.load(file, allow_pickle=False) as d:
                if not len(d["texts"]):
                    continue
                for label, sha in zip(d["texts"], d["hashes"], strict=True):
                    if label in seen or sha in seen:
                        raise ValueError("Duplicate text or image across data")
                    seen.update([label, sha])
                    fingerprint.update((name + label + sha).encode())
                    labels.append([ABC.index(c) for c in label])
                images.append(d["images"])
        x = np.concatenate(images)
        if x.shape != (len(labels), 24, 128) or x.dtype != np.uint8:
            raise ValueError("Unexpected cache shape")
        fingerprint.update(x)
        size = min(len(x), 384 if name == "train" else 96) if pilot else len(x)
        splits[name] = (
            torch.from_numpy(x[:size, None].copy()),
            torch.tensor(labels[:size]),
        )
    if extras:
        allowed = {tuple(row) for row in splits["train"][1].tolist()}
        more = []
        targets = []
        for path in extras:
            with np.load(path) as d:
                for image, label, sha in zip(
                    d["images"], d["texts"], d["hashes"], strict=True
                ):
                    ids = tuple(ABC.index(c) for c in label)
                    if pilot and ids not in allowed:
                        continue
                    if ids not in allowed or sha in seen:
                        raise ValueError("Invalid extra training view")
                    seen.add(sha)
                    more.append(image)
                    targets.append(ids)
                    fingerprint.update(image)
                    fingerprint.update((label + sha).encode())
        if more:
            a, b = splits["train"]
            splits["train"] = (
                torch.cat([a, torch.from_numpy(np.stack(more)[:, None])]),
                torch.cat([b, torch.tensor(targets)]),
            )
    return splits, fingerprint.hexdigest()


@torch.no_grad()
def evaluate(net, data, pooled=False):
    """Compute exact and character counts without confidence filtering."""
    net.eval()
    x, y = data

    def predict(batch):
        a = batch.float() / 255
        if not pooled:
            return net(a).argmax(-1)
        padded = nn.functional.pad(a, (2, 2, 1, 1), mode="replicate")
        scores = [
            (net(padded[:, :, j : j + 24, i : i + 128]).softmax(-1) + 1e-10).log()
            for i, j in ((2, 1), (0, 1), (4, 1), (2, 0), (2, 2))
        ]
        return torch.stack(scores).mean(0).argmax(-1)

    match = torch.cat([predict(b) for b in x.split(BATCH)]) == y
    return {
        "exact": int(match.all(1).sum()),
        "count": len(y),
        "correct_chars": int(match.sum()),
    }


def save_model(net, folder, data, meta):
    """Export and verify variable-batch ONNX before replacing local output."""
    path = folder / "ocr.onnx"
    tmp = folder / "candidate.onnx"
    module = nn.Sequential(net.eval(), nn.Softmax(dim=-1)).eval()
    x = data[0][:3].float() / 255
    torch.onnx.export(
        module,
        x,
        tmp,
        input_names=["image"],
        output_names=["prob"],
        opset_version=17,
        dynamo=False,
        dynamic_axes={"image": {0: "N"}, "prob": {0: "N"}},
    )
    onnx.checker.check_model(str(tmp))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    session = ort.InferenceSession(
        tmp.read_bytes(), opts, providers=["CPUExecutionProvider"]
    )
    for b in [x[:1], x]:
        out = session.run(None, {"image": b.numpy()})[0]
        np.testing.assert_allclose(out, module(b).detach().numpy(), atol=1e-4)
    tmp.replace(path)
    cfg = {
        "schema": 1,
        "version": "1",
        "source": "training/train_cnn.py",
        "license": "Local experiment; review before distribution",
        "file": path.name,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "dataset": CREDIT,
        "decoder": "ua_cnn",
        "slots": "LLDDDDLL",
        "alphabet": ABC,
        "layout": "NCHW",
        "size": [128, 24],
        "color": "GRAY",
        "scale": 1 / 255,
        "preprocessing": "sequence_tensor",
        "input": "image",
        "outputs": ["prob"],
        "format": "probabilities",
        **meta,
    }
    (folder / "ocr.json").write_text(json.dumps(cfg, indent=2), encoding="utf8")
    return session


def main():
    """Resume the last full epoch and select the best weights on validation only."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--improve", action="store_true")
    parser.add_argument("--v3", action="store_true")
    parser.add_argument("--v4", action="store_true")
    args = parser.parse_args()
    args.v3 = args.v3 or args.v4
    args.improve = args.improve or args.v3
    folder = Path("local/cnn-pilot" if args.pilot else "local/cnn")
    if args.improve:
        folder = Path("local/cnn-v2-pilot" if args.pilot else "local/cnn-v2")
    if args.v3:
        folder = Path("local/cnn-v3-pilot" if args.pilot else "local/cnn-v3")
    if args.v4:
        folder = Path("local/cnn-v4-pilot" if args.pilot else "local/cnn-v4")
    folder.mkdir(parents=True, exist_ok=True)
    checkpoint = folder / "state.pt"
    torch.set_num_threads(2)
    torch.manual_seed(912)
    extras = []
    if args.improve:
        from training.extra_views import prepare

        extras = prepare(args.pilot)
    data, digest = load(args.pilot, extras)
    x, y = data["train"]
    epochs = 1 if args.pilot else (10 if args.improve else 20)
    print("Train/val/test", *[len(a) for a, _ in data.values()], flush=True)
    model = Reader()
    best = None
    best_epoch = first = 0
    high = -1
    if args.improve:
        parent = Path("local/cnn-v2/state.pt" if args.v3 else "local/cnn/state.pt")
        if args.v4:
            parent = Path("local/cnn-v3/state.pt")
            model.features.append(Context())
        previous = torch.load(parent, map_location="cpu", weights_only=True)
        model.load_state_dict(previous["best"])
        if args.v3 and not args.v4:
            model.features.append(Context())
        best = copy.deepcopy(model.state_dict())
        high = evaluate(model, data["val"], args.v3)["exact"]
        print("Starting validation", high, flush=True)
        digest = hashlib.sha256(
            (digest + hashlib.sha256(parent.read_bytes()).hexdigest()).encode()
        ).hexdigest()
    if args.v4:
        opt = torch.optim.AdamW(model.parameters(), lr=0.00012)
    elif args.v3:
        context = list(model.features[-1].parameters())
        base = [p for p in model.parameters() if all(p is not q for q in context)]
        opt = torch.optim.AdamW(
            [{"params": base, "lr": 0.00014}, {"params": context, "lr": 0.001}]
        )
    else:
        opt = torch.optim.AdamW(
            model.parameters(), lr=0.00035 if args.improve else 0.002
        )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, epochs, eta_min=0.00002 if args.v3 else 0.0001
    )
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["digest"] != digest:
            raise ValueError("Cache changed since checkpoint")
        model.load_state_dict(state["current"])
        opt.load_state_dict(state["opt"])
        schedule.load_state_dict(state["schedule"])
        first, best_epoch, high, best = (
            state["epoch"],
            state["best_epoch"],
            state["high"],
            state["best"],
        )
        print("Resuming after epoch", first, flush=True)
    for epoch in range(first, epochs):
        start = time.monotonic()
        torch.manual_seed(912 + epoch)
        model.train()
        for idx in torch.randperm(len(x)).split(BATCH):
            pixels = x[idx].float() / 255
            if args.improve:
                # Small shifts model real crop offsets without changing character order.
                affine = torch.eye(2, 3).expand(len(idx), -1, -1).clone()
                affine[:, :, 2] = (torch.rand(len(idx), 2) - 0.5) * torch.tensor(
                    [0.065, 0.15]
                )
                affine[:, 0, 0] += (torch.rand(len(idx)) - 0.5) * 0.06
                if args.v3:
                    affine[:, 1, 0] = (torch.rand(len(idx)) - 0.5) * 0.12
                    affine[:, 1, 1] += (torch.rand(len(idx)) - 0.5) * 0.12
                grid = nn.functional.affine_grid(
                    affine, pixels.shape, align_corners=False
                )
                if args.v4:
                    # Simulate either viewing direction on a subset of each batch.
                    k = (torch.rand(len(idx), 1, 1) - 0.5) * 0.30
                    k *= torch.rand_like(k) < 0.35
                    u, v = grid.unbind(-1)
                    denom = 1 + k * u
                    grid = torch.stack(((u + k) / denom, v / denom), -1)
                pixels = nn.functional.grid_sample(
                    pixels, grid, padding_mode="border", align_corners=False
                )
            if args.v4:
                low = nn.functional.avg_pool2d(pixels, 2)
                low = nn.functional.interpolate(
                    low, scale_factor=2, mode="bilinear", align_corners=False
                )
                pixels = torch.where(torch.rand(len(idx), 1, 1, 1) < 0.16, low, pixels)
            pixels = (pixels + torch.randn_like(pixels) * 0.025).clamp_(0, 1)
            logits = model(pixels)
            loss = nn.functional.cross_entropy(logits.flatten(0, 1), y[idx].flatten())
            if args.v3:
                per_slot = nn.functional.cross_entropy(
                    logits.transpose(1, 2), y[idx], reduction="none"
                )
                loss = 0.75 * loss + 0.25 * per_slot.amax(1).clamp(max=5).mean()
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        schedule.step()
        metric = evaluate(model, data["val"], args.v3)
        if metric["exact"] > high:
            high = metric["exact"]
            best_epoch = epoch + 1
            best = copy.deepcopy(model.state_dict())
        tmp = folder / "new.pt"
        torch.save(
            {
                "current": model.state_dict(),
                "opt": opt.state_dict(),
                "schedule": schedule.state_dict(),
                "epoch": epoch + 1,
                "best_epoch": best_epoch,
                "best": best,
                "high": high,
                "digest": digest,
            },
            tmp,
        )
        tmp.replace(checkpoint)
        duration = time.monotonic() - start
        print(
            f"Epoch {epoch + 1}/{epochs} val {metric['exact']}/{metric['count']} best {best_epoch} time {duration:.1f}s remaining ~{duration * (epochs - epoch - 1) / 60:.1f} min",
            flush=True,
        )
    model.load_state_dict(best)
    meta = {
        "best_epoch": best_epoch,
        "train_count": len(x),
        "cache_sha256": digest,
        "seed": 912,
        "pilot": args.pilot,
        "improved_run": args.improve,
        "selection_views": 5 if args.v3 else 1,
        "perspective_training": args.v4,
    }
    session = save_model(model, folder, data["val"], meta)
    for split in ("val", "test"):
        a, b = data[split]
        pred = np.concatenate(
            [
                session.run(None, {"image": batch.float().numpy() / 255})[0].argmax(-1)
                for batch in a.split(BATCH)
            ]
        )
        hit = pred == b.numpy()
        meta[split] = {
            "exact": int(hit.all(1).sum()),
            "count": len(b),
            "correct_chars": int(hit.sum()),
        }
    if args.v3:
        from platevision.cnn import ensemble
        from platevision.model_manager import ModelManager
        from platevision.runtime import Network

        net = Network(folder / "ocr.json", ModelManager(offline=True), "cpu", 2, 1)
        for split in ("val", "test"):
            a, b = data[split]
            pred = np.stack(
                [
                    out[0].argmax(-1)
                    for out in ensemble(net, a.numpy().astype(np.float32) / 255)
                ]
            )
            hit = pred == b.numpy()
            meta[split + "_five"] = {
                "exact": int(hit.all(1).sum()),
                "count": len(b),
                "correct_chars": int(hit.sum()),
            }
        cfg = json.loads((folder / "ocr.json").read_bytes())
        (folder / "ocr-five.json").write_text(
            json.dumps({**cfg, "views": 5}, indent=2), encoding="utf8"
        )
        print("Five views", meta["test_five"])
    if meta["val_five" if args.v3 else "val"]["exact"] != high:
        raise ValueError("Exported validation mismatch")
    (folder / "result.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    print("ONNX verified", folder, meta["test"])
    if args.v4 and not args.pilot:
        from benchmarks.cnn_views import compare

        compare(folder)


if __name__ == "__main__":
    main()
