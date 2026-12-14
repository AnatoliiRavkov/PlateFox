"""Fine-tune the v4 one-line UA reader with hard-example oversampling (v6 candidate).

Starts from local/cnn-v4/state.pt (best weights, never modified) and writes only to
local/cnn-v6 (or local/cnn-v6-pilot). Each epoch first scores every train crop with the
current model and samples a new epoch with extra weight on misread and high-loss crops.
Augmentation and loss follow the v4 recipe. Weights are selected on validation with
five views; test numbers are reported once at the end and never used for selection.
Restarting resumes after the last finished epoch.
"""

import argparse
import copy
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from training.train_cnn import BATCH, Context, Reader, evaluate, load, save_model

PARENT = Path("local/cnn-v4/state.pt")
EPOCHS = 6
LR = 0.00006
WRONG_WEIGHT = 4.0
TAIL_WEIGHT = 2.0
TAIL = 0.10


@torch.no_grad()
def difficulty(model, x, y):
    """Per-crop loss and correctness without augmentation."""
    model.eval()
    losses, wrong = [], []
    for a, b in zip(x.split(512), y.split(512), strict=True):
        logits = model(a.float() / 255)
        losses.append(
            nn.functional.cross_entropy(logits.transpose(1, 2), b, reduction="none").sum(1)
        )
        wrong.append((logits.argmax(-1) != b).any(1))
    return torch.cat(losses), torch.cat(wrong)


def sampling_weights(loss, wrong):
    weights = torch.ones(len(loss))
    weights += WRONG_WEIGHT * wrong.float()
    weights += TAIL_WEIGHT * (loss >= torch.quantile(loss, 1 - TAIL)).float()
    return weights


def augment(pixels):
    """The v4 training augmentation: shifts, slant, perspective, low resolution, noise."""
    n = len(pixels)
    affine = torch.eye(2, 3).expand(n, -1, -1).clone()
    affine[:, :, 2] = (torch.rand(n, 2) - 0.5) * torch.tensor([0.065, 0.15])
    affine[:, 0, 0] += (torch.rand(n) - 0.5) * 0.06
    affine[:, 1, 0] = (torch.rand(n) - 0.5) * 0.12
    affine[:, 1, 1] += (torch.rand(n) - 0.5) * 0.12
    grid = nn.functional.affine_grid(affine, pixels.shape, align_corners=False)
    k = (torch.rand(n, 1, 1) - 0.5) * 0.30
    k *= torch.rand_like(k) < 0.35
    u, v = grid.unbind(-1)
    denom = 1 + k * u
    grid = torch.stack(((u + k) / denom, v / denom), -1)
    pixels = nn.functional.grid_sample(pixels, grid, padding_mode="border", align_corners=False)
    low = nn.functional.avg_pool2d(pixels, 2)
    low = nn.functional.interpolate(low, scale_factor=2, mode="bilinear", align_corners=False)
    pixels = torch.where(torch.rand(n, 1, 1, 1) < 0.16, low, pixels)
    return (pixels + torch.randn_like(pixels) * 0.025).clamp_(0, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true", help="Tiny run to check resume/export")
    args = parser.parse_args()
    folder = Path("local/cnn-v6-pilot" if args.pilot else "local/cnn-v6")
    folder.mkdir(parents=True, exist_ok=True)
    checkpoint = folder / "state.pt"
    torch.set_num_threads(2)
    from training.extra_views import prepare

    data, digest = load(args.pilot, prepare(args.pilot))
    x, y = data["train"]
    epochs = 2 if args.pilot else EPOCHS
    print("Train/val/test", *[len(a) for a, _ in data.values()], flush=True)
    digest = hashlib.sha256(
        (digest + hashlib.sha256(PARENT.read_bytes()).hexdigest()
         + f"hard {EPOCHS} {LR} {WRONG_WEIGHT} {TAIL_WEIGHT} {TAIL}").encode()
    ).hexdigest()
    model = Reader()
    model.features.append(Context())
    model.load_state_dict(torch.load(PARENT, map_location="cpu", weights_only=True)["best"])
    best = copy.deepcopy(model.state_dict())
    high = evaluate(model, data["val"], True)["exact"]
    start_high = high
    best_epoch = first = 0
    print("Starting validation (five views)", high, flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00001)
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["digest"] != digest:
            raise ValueError("Data, parent or settings changed since checkpoint")
        model.load_state_dict(state["current"])
        opt.load_state_dict(state["opt"])
        schedule.load_state_dict(state["schedule"])
        first, best_epoch, high, best = (
            state["epoch"], state["best_epoch"], state["high"], state["best"]
        )
        print("Resuming after epoch", first, flush=True)
    for epoch in range(first, epochs):
        start = time.monotonic()
        torch.manual_seed(1912 + epoch)
        loss, wrong = difficulty(model, x, y)
        order = torch.multinomial(sampling_weights(loss, wrong), len(x), replacement=True)
        print(f"Epoch {epoch + 1}: {int(wrong.sum())} train crops misread", flush=True)
        model.train()
        for idx in order.split(BATCH):
            logits = model(augment(x[idx].float() / 255))
            target = y[idx]
            loss = nn.functional.cross_entropy(logits.flatten(0, 1), target.flatten())
            per_slot = nn.functional.cross_entropy(
                logits.transpose(1, 2), target, reduction="none"
            )
            loss = 0.75 * loss + 0.25 * per_slot.amax(1).clamp(max=5).mean()
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        schedule.step()
        metric = evaluate(model, data["val"], True)
        if metric["exact"] > high:
            high, best_epoch = metric["exact"], epoch + 1
            best = copy.deepcopy(model.state_dict())
        tmp = folder / "new.pt"
        torch.save(
            {"current": model.state_dict(), "opt": opt.state_dict(),
             "schedule": schedule.state_dict(), "epoch": epoch + 1,
             "best_epoch": best_epoch, "best": best, "high": high, "digest": digest},
            tmp,
        )
        tmp.replace(checkpoint)
        duration = time.monotonic() - start
        print(
            f"Epoch {epoch + 1}/{epochs} val five {metric['exact']}/{metric['count']} "
            f"best {best_epoch} ({high}) time {duration / 60:.1f} min "
            f"remaining ~{duration * (epochs - epoch - 1) / 60:.0f} min",
            flush=True,
        )
    model.load_state_dict(best)
    meta = {
        "parent": str(PARENT), "best_epoch": best_epoch, "train_count": len(x),
        "cache_sha256": digest, "seed": 1912, "pilot": args.pilot,
        "hard_examples": {"wrong_weight": WRONG_WEIGHT, "tail_weight": TAIL_WEIGHT,
                          "tail": TAIL, "epochs": epochs, "lr": LR},
        "selection_views": 5, "perspective_training": True,
        "val_five_start": start_high,
    }
    save_model(model, folder, data["val"], meta)
    from platefox.cnn import ensemble
    from platefox.model_manager import ModelManager
    from platefox.runtime import Network

    net = Network(folder / "ocr.json", ModelManager(offline=True), "cpu", 2, 1)
    for split in ("val", "test"):
        a, b = data[split]
        pred = np.stack([out[0].argmax(-1) for out in ensemble(net, a.numpy().astype(np.float32) / 255)])
        hit = pred == b.numpy()
        meta[split + "_five"] = {"exact": int(hit.all(1).sum()), "count": len(b),
                                 "correct_chars": int(hit.sum())}
    if meta["val_five"]["exact"] != high:
        raise ValueError("Exported validation mismatch")
    cfg = json.loads((folder / "ocr.json").read_bytes())
    (folder / "ocr-perspective.json").write_text(
        json.dumps({**cfg, "views": 5, "perspective_retry": True}, indent=2), encoding="utf8"
    )
    (folder / "result.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    print("Done. val five", start_high, "->", high, "| test five", meta["test_five"], flush=True)
    print("Candidate manifest:", folder / "ocr-perspective.json", "(v4 unchanged)", flush=True)


if __name__ == "__main__":
    main()
