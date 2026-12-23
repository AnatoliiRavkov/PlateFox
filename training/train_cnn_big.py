"""Train a larger one-line UA reader on road- and night-like crops (v8).

Same 128x24 input and eight slots as v7, so the library needs no change: the dashcam plates
that fail are 60-100 px wide and already fit. The network is about 15 times heavier than v7
and starts from scratch. Training crops imitate detector crops of night video (slant, loose
margins, few source pixels, motion blur, glare, noise, compression, camera sharpening) and
are then normalized again exactly as the library does before OCR.

Epochs are selected on AUTO.RIA validation crops, clean plus a fixed degraded copy. Dashcam
development trips are only scored at the end; held-out trips are never read here.
Restarting resumes after the last finished epoch. Other models are never modified.
"""

import argparse
import copy
import hashlib
import json
import math
import time
from pathlib import Path

import torch
from torch import nn

from training.train_cnn import Context, Reader, evaluate, load, save_model
from training.train_cnn_hard import augment
from training.train_cnn_letters import ALPHABET, letters_data, prepare

EPOCHS = 14
BATCH = 128
LR = 0.003
SEED = 2026
LOG = Path("local/cnn-v8.log")
PREVIOUS = Path("local/cnn-v7-road")


def log(*parts):
    text = " ".join(map(str, parts))
    print(text, flush=True)
    with LOG.open("a", encoding="utf8") as f:
        f.write(text + "\n")


def conv(a, b, stride=1, kernel=3):
    return nn.Sequential(nn.Conv2d(a, b, kernel, stride, kernel // 2, bias=False), nn.BatchNorm2d(b))


class Block(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.body = nn.Sequential(conv(n, n), nn.ReLU(), conv(n, n))

    def forward(self, x):
        return torch.relu(x + self.body(x))


class BigReader(nn.Module):
    """Residual encoder with eight horizontal positions, same interface as Reader."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            conv(1, 24), nn.ReLU(),
            conv(24, 32, 2), nn.ReLU(), Block(32),
            conv(32, 64, 2), nn.ReLU(), Block(64),
            conv(64, 128, 2), nn.ReLU(), Block(128), Block(128))
        self.head = nn.Sequential(
            nn.Conv2d(128, 192, (3, 4), (1, 2), (0, 1), bias=False), nn.BatchNorm2d(192), nn.ReLU(),
            nn.Conv2d(192, 192, (1, 3), padding=(0, 1)), nn.ReLU(), nn.Dropout(0.2),
            nn.Conv2d(192, len(ALPHABET), 1))
        letters = torch.tensor([c.isalpha() for c in ALPHABET])
        slots = torch.tensor([c == "L" for c in "LLDDDDLL"])
        self.register_buffer("mask", (slots[:, None] != letters[None, :]).float() * -100)

    def forward(self, x):
        return self.head(self.features(x)).squeeze(2).transpose(1, 2) + self.mask


def previous():
    """v7-road, scored on the same validation copies for comparison."""
    model = Reader()
    model.features.append(Context())
    model.head[-1] = nn.Conv2d(96, len(ALPHABET), 1)
    model.register_buffer("mask", torch.zeros(8, len(ALPHABET)))
    model.load_state_dict(torch.load(PREVIOUS / "state.pt", map_location="cpu", weights_only=True)["best"])
    return model


def normalize(photo):
    """platefox.standard.sequence_tensor: dark ink becomes 1 between the 5th and 90th percentile."""
    low, high = torch.quantile(photo.flatten(1), torch.tensor([0.05, 0.9]), dim=1)
    low, high = low.view(-1, 1, 1, 1), high.view(-1, 1, 1, 1)
    return ((high - photo) / (high - low).clamp_min(0.02)).clamp(0, 1)


def placement(pixels, chance=0.6):
    """Detector-like crops: slanted text, loose margins and something else beside the plate."""
    n = len(pixels)

    def u(low, high):
        return low + (high - low) * torch.rand(n)

    theta = torch.zeros(n, 2, 3)
    theta[:, 0, 0] = u(0.97, 1.22)
    theta[:, 0, 1] = u(-0.13, 0.13)
    theta[:, 0, 2] = u(-1, 1) * (theta[:, 0, 0] - 0.97)
    theta[:, 1, 0] = u(-0.1, 0.1)
    theta[:, 1, 1] = u(0.92, 1.35)
    theta[:, 1, 2] = u(-1, 1) * (theta[:, 1, 1] - 0.92)
    grid = nn.functional.affine_grid(theta, pixels.shape, align_corners=False)
    moved = nn.functional.grid_sample(pixels, grid, padding_mode="zeros", align_corners=False)
    inside = nn.functional.grid_sample(torch.ones_like(pixels), grid, padding_mode="zeros", align_corners=False)
    clutter = nn.functional.interpolate(torch.rand(n, 1, 4, 16), size=(24, 128), mode="bilinear", align_corners=False)
    fill = u(0, 1).view(-1, 1, 1, 1) * (torch.rand(n, 1, 1, 1) < 0.7)
    outside = (fill + (clutter - 0.5) * 1.2 * (torch.rand(n, 1, 1, 1) < 0.5)).clamp(0, 1)
    out = moved + (1 - inside) * outside
    return torch.where(torch.rand(n, 1, 1, 1) < chance, out, pixels)


def night(pixels, chance=0.65):
    """Dashcam look in the photo domain (ink dark), then the library normalization."""
    out = pixels.clone()
    chosen = torch.nonzero(torch.rand(len(pixels)) < chance).flatten()
    if not len(chosen):  # split() of an empty tensor still yields one empty part
        return out
    ys = torch.linspace(-1, 1, 24).view(1, 1, 24, 1)
    xs = torch.linspace(-1, 1, 128).view(1, 1, 1, 128)
    for part in chosen.split(12):

        def u(low, high, like=part):
            return low + (high - low) * torch.rand(len(like), 1, 1, 1)

        photo = u(0.05, 0.35) + (1 - pixels[part]) * u(0.25, 0.65)
        photo = photo + u(-0.1, 0.1) * xs + u(-0.06, 0.06) * ys
        # A headlight or lamp washes out part of the plate.
        blob = torch.exp(-(((xs - u(-1.2, 1.2)) / u(0.1, 0.5)) ** 2 + ((ys - u(-1.5, 1.5)) / u(0.3, 1.0)) ** 2))
        photo = (photo + blob * u(0.1, 0.6) * (u(0, 1) < 0.15)).clamp(0, 1)
        w = int(torch.randint(48, 129, (1,)))
        small = nn.functional.interpolate(photo, size=(max(10, round(w * 0.21)), w), mode="area")
        if torch.rand(1) < 0.35:
            k = 5 if w >= 90 and torch.rand(1) < 0.4 else 3
            small = nn.functional.avg_pool2d(small, (1, k), 1, (0, k // 2), count_include_pad=False)
        small = small + torch.randn_like(small) * u(0, 0.03)
        if torch.rand(1) < 0.2:
            # Strong video compression keeps mostly the block averages.
            mean = nn.functional.avg_pool2d(small, 4, 4, ceil_mode=True, count_include_pad=False)
            mean = nn.functional.interpolate(mean, scale_factor=4)[:, :, :small.shape[2], :w]
            small = small + (mean - small) * u(0.05, 0.35)
        # Cameras sharpen: thin strokes with halos.
        soft = nn.functional.avg_pool2d(small, 3, 1, 1, count_include_pad=False)
        small = small + (small - soft) * u(0, 2.5)
        photo = nn.functional.interpolate(small, size=(24, 128), mode="bicubic", align_corners=False)
        out[part] = normalize(photo)
    return out

def rate(step, total):
    """Short warm-up, then cosine decay. Depends only on the step, so resuming is exact."""
    warm = total * 0.04
    if step < warm:
        return LR * (step + 1) / warm
    return 0.00002 + (LR - 0.00002) * 0.5 * (1 + math.cos(math.pi * (step - warm) / (total - warm)))


def train(data, letters, digest, args):
    folder = Path("local/cnn-v8" + ("-pilot" if args.pilot else ""))
    folder.mkdir(parents=True, exist_ok=True)
    checkpoint = folder / "state.pt"
    epochs = 2 if args.pilot else EPOCHS
    x = torch.cat([data["train"][0], letters["train"][0]])
    y = torch.cat([data["train"][1], letters["train"][1]])
    torch.manual_seed(77)
    sets = {"old": data["val"], "new": letters["val"]}
    for name in ("old", "new"):
        a, b = sets[name]
        sets[name + "-night"] = ((night(placement(a.float() / 255, 1.0), 1.0) * 255).round().to(torch.uint8), b)

    def check(model):
        scores = {k: evaluate(model, v, True) for k, v in sets.items()}
        text = " ".join(f"{k} {s['exact']}/{s['count']}" for k, s in scores.items())
        return sum(s["exact"] for s in scores.values()), text, scores

    torch.manual_seed(SEED)
    model = BigReader()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.02)
    digest = hashlib.sha256(f"{digest} {epochs} {BATCH} {LR} {SEED} {ALPHABET}".encode()).hexdigest()
    first = best_epoch = high = 0
    best = None
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["digest"] != digest:
            raise ValueError(f"Data or settings changed since {checkpoint}")
        model.load_state_dict(state["current"])
        opt.load_state_dict(state["opt"])
        first, best_epoch, high, best = state["epoch"], state["best_epoch"], state["high"], state["best"]
        log(f"Продолжаю после эпохи {first}/{epochs}")
    else:
        log("Для сравнения, модель v7:", check(previous())[1])
    steps = math.ceil(len(x) / BATCH)
    for epoch in range(first, epochs):
        start = time.monotonic()
        torch.manual_seed(SEED + epoch)
        model.train()
        for step, idx in enumerate(torch.randperm(len(x)).split(BATCH)):
            for group in opt.param_groups:
                group["lr"] = rate(epoch * steps + step, epochs * steps)
            pixels, target = night(placement(augment(x[idx].float() / 255))), y[idx]
            per_slot = nn.functional.cross_entropy(model(pixels).transpose(1, 2), target, reduction="none")
            loss = 0.75 * per_slot.mean() + 0.25 * per_slot.amax(1).clamp(max=5).mean()
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            if step % 10 == 9 or step + 1 == steps:
                spent = (time.monotonic() - start) / 60
                print(f"\rэпоха {epoch + 1}/{epochs}: {100 * (step + 1) // steps}%, "
                      f"до конца эпохи ~{spent * (steps - step - 1) / (step + 1):.0f} мин   ", end="", flush=True)
            if args.steps and step + 1 >= args.steps:
                print(f"\n{args.steps} шагов из {steps}: {time.monotonic() - start:.0f} с")
                return None
        total, text, _ = check(model)
        if best is None or total > high:
            high, best_epoch, best = total, epoch + 1, copy.deepcopy(model.state_dict())
        tmp = folder / "new.pt"
        torch.save({"current": model.state_dict(), "opt": opt.state_dict(), "epoch": epoch + 1,
                    "best_epoch": best_epoch, "best": best, "high": high, "digest": digest}, tmp)
        tmp.replace(checkpoint)
        minutes = (time.monotonic() - start) / 60
        print("\r", end="")
        log(f"эпоха {epoch + 1}/{epochs}: {text}; лучшая {best_epoch}; "
            f"{minutes:.1f} мин, осталось ~{minutes * (epochs - epoch - 1):.0f} мин")
        if args.stop_after and epoch + 1 >= args.stop_after:
            return None
    model.load_state_dict(best)
    meta = {"best_epoch": best_epoch, "train_count": len(x), "cache_sha256": digest, "seed": SEED,
            "pilot": args.pilot, "selection_views": 5, "source": "training/train_cnn_big.py",
            "alphabet": ALPHABET}
    save_model(model, folder, data["val"], meta)
    cfg = json.loads((folder / "ocr.json").read_text("utf8"))
    (folder / "ocr-perspective.json").write_text(
        json.dumps({**cfg, "views": 5, "perspective_retry": True}, indent=2), "utf8")
    meta["val"] = check(model)[2]
    meta["test"] = {"old": evaluate(model, data["test"], True), "new": evaluate(model, letters["test"], True)}
    (folder / "result.json").write_text(json.dumps(meta, indent=2), "utf8")
    log(f"Лучшая эпоха {best_epoch}; вырезки test:",
        " ".join(f"{k} {s['exact']}/{s['count']}" for k, s in meta["test"].items()))
    return folder / "ocr-perspective.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true", help="Tiny run to check resume and export")
    parser.add_argument("--steps", type=int, help="Time this many training steps and exit without saving")
    parser.add_argument("--stop-after", type=int, help="Stop after this epoch; run again to continue")
    args = parser.parse_args()
    torch.set_num_threads(2)
    from training.extra_views import prepare as views

    log(time.strftime("\n%Y-%m-%d %H:%M"), "Загружаю данные...")
    files = prepare()
    data, digest = load(args.pilot, views(args.pilot))
    letters = letters_data(files, args.pilot)
    digest += "".join(hashlib.sha256(p.read_bytes()).hexdigest() for p in files.values())
    log("Вырезок, старые + с новыми буквами:",
        ", ".join(f"{k} {len(data[k][0])}+{len(letters[k][0])}" for k in data))
    manifest = train(data, letters, digest, args)
    if manifest is None:
        return
    if Path("local/dashcam-set/labels.json").exists():
        from benchmarks.dashcam_score import compare_ocr

        log("Кадры регистратора, часть для настройки, рамки размечены вручную:")
        for line in compare_ocr([PREVIOUS / "ocr-perspective.json", manifest]):
            log(" ", line)
    log("ГОТОВО. Результаты в", LOG)


if __name__ == "__main__":
    main()
