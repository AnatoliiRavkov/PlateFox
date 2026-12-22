"""Fine-tune the one-line UA reader on every letter found on AUTO.RIA plates (v7).

v4 was trained only on ABCEHIKMOPTX: 9445 train plates with D, F, G, L, Y, Z were dropped,
so it can never read them. This run starts from the v4 weights, adds outputs for those
letters and trains on the old crops plus the dropped ones, from local data only.

Two variants: "plain" keeps the v4 augmentation; "road" adds low resolution, blur, dim and
low-contrast crops, as in dashcam video. Epochs are selected on validation crops (clean plus
a fixed degraded copy). local/cnn-v4 is never modified. Restarting resumes after the last
finished epoch. Held-out dashcam trips ("test") are never read here.
"""

import argparse
import copy
import hashlib
import io
import json
import re
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch import nn

from platefox.standard import sequence_tensor
from training.autoria_sample import ROOT, blocks, directory
from training.train_cnn import ABC, BATCH, Context, Reader, evaluate, load, save_model
from training.train_cnn_hard import augment

PARENT = Path("local/cnn-v4/state.pt")
NEW = "DFGLYZ"
ALPHABET = ABC + NEW
EPOCHS = 12
LR = 0.0005
LOG = Path("local/cnn-v7.log")


def log(*parts):
    text = " ".join(map(str, parts))
    print(text, flush=True)
    with LOG.open("a", encoding="utf8") as f:
        f.write(text + "\n")


def split_size(archive, split):
    return sum(f"/{split}/ann/" in i.filename and i.file_size > 0 for i in archive.infolist())


def prepare():
    """Cache rectified crops whose labels have a new letter; no label or image crosses splits."""
    target = ROOT / "letters"
    target.mkdir(exist_ok=True)
    cv2.setNumThreads(1)
    pattern = re.compile(f"[{ABC[:12]}{NEW}]{{2}}[0-9]{{4}}[{ABC[:12]}{NEW}]{{2}}")
    files, reserved, seen = {}, set(), set()
    with directory() as archive:
        for split in ("test", "val", "train"):
            path = files[split] = target / f"{split}.npz"
            if not path.exists():
                xs, ts, hs = [], [], []
                count = split_size(archive, split)
                for first, pairs in blocks(archive, split, count):
                    print(f"\rПодготовка {split}: {first}/{count}", end="", flush=True)
                    for ann, raw in pairs:
                        label = json.loads(ann)["description"].strip().upper()
                        if not pattern.fullmatch(label) or not set(label) & set(NEW):
                            continue
                        digest = hashlib.sha256(raw).hexdigest()
                        if label in reserved or digest in seen:
                            continue
                        seen.add(digest)
                        with Image.open(io.BytesIO(raw)) as image:
                            x = sequence_tensor(image.convert("RGB"))
                        if x is not None:
                            xs.append(np.rint(x[0] * 255).astype(np.uint8))
                            ts.append(label)
                            hs.append(digest)
                print()
                tmp = target / f"{split}.tmp.npz"
                np.savez(tmp, images=np.asarray(xs), texts=ts, hashes=hs)
                tmp.replace(path)
            with np.load(path) as d:
                texts = set(d["texts"].tolist())
                seen.update(d["hashes"].tolist())
            if texts & reserved:
                raise ValueError("Plate text crosses splits")
            reserved |= texts
    return files


def letters_data(files, pilot):
    out = {}
    for split, path in files.items():
        with np.load(path) as d:
            n = 256 if pilot else len(d["texts"])
            out[split] = (torch.from_numpy(d["images"][:n, None].copy()),
                          torch.tensor([[ALPHABET.index(c) for c in t] for t in d["texts"][:n]]))
    return out


def extended():
    """v4 with extra output channels; old letters keep their exact weights."""
    model = Reader()
    model.features.append(Context())
    model.load_state_dict(torch.load(PARENT, map_location="cpu", weights_only=True)["best"])
    old = model.head[-1]
    new = nn.Conv2d(old.in_channels, len(ALPHABET), 1)
    with torch.no_grad():
        new.weight[:len(ABC)] = old.weight
        new.bias[:len(ABC)] = old.bias
        # Start unlikely, so old plates are read as before on the first step.
        new.weight[len(ABC):] *= 0.1
        new.bias[len(ABC):] = old.bias[:12].mean() - 4
    model.head[-1] = new
    letters = torch.tensor([c.isalpha() for c in ALPHABET])
    slots = torch.tensor([c == "L" for c in "LLDDDDLL"])
    model.mask = (slots[:, None] != letters[None, :]).float() * -100
    return model


def degrade(pixels, chance=0.5):
    """Dashcam-like loss of detail: few source pixels, motion blur, weak or uneven contrast."""
    n = len(pixels)
    out = pixels.clone()
    for part in torch.randperm(n).chunk(6):
        # Network input is 128 px wide; road plates are often only 45-100 px.
        w = int(torch.randint(40, 100, (1,)))
        small = nn.functional.interpolate(pixels[part], size=(max(8, round(w * .22)), w), mode="area")
        small = nn.functional.interpolate(small, size=(24, 128), mode="bilinear", align_corners=False)
        k = int(torch.randint(0, 3, (1,))) * 2 + 1
        if k > 1:
            small = nn.functional.avg_pool2d(small, (1, k), 1, (0, k // 2), count_include_pad=False)
        out[part] = small
    gain = 0.45 + 0.65 * torch.rand(n, 1, 1, 1)
    shift = (torch.rand(n, 1, 1, 1) - 0.3) * 0.3
    slope = (torch.rand(n, 1, 1, 1) - 0.5) * 0.4 * torch.linspace(-1, 1, 128)
    out = out * gain + shift + slope + torch.randn_like(out) * 0.05 * torch.rand(n, 1, 1, 1)
    return torch.where(torch.rand(n, 1, 1, 1) < chance, out, pixels).clamp(0, 1)


def train(variant, data, letters, digest, pilot):
    folder = Path(f"local/cnn-v7-{variant}" + ("-pilot" if pilot else ""))
    folder.mkdir(parents=True, exist_ok=True)
    checkpoint = folder / "state.pt"
    epochs = 2 if pilot else EPOCHS
    x = torch.cat([data["train"][0], letters["train"][0]])
    y = torch.cat([data["train"][1], letters["train"][1]])
    torch.manual_seed(77)
    sets = {"old": data["val"], "new": letters["val"]}
    for name in ("old", "new"):
        a, b = sets[name]
        sets[name + "-road"] = ((degrade(a.float() / 255, 1.0) * 255).round().to(torch.uint8), b)
    torch.manual_seed(2012)
    model = extended()
    digest = hashlib.sha256(f"{digest} {variant} {epochs} {LR} {ALPHABET}".encode()).hexdigest()

    def check():
        scores = {k: evaluate(model, v, True) for k, v in sets.items()}
        text = " ".join(f"{k} {s['exact']}/{s['count']}" for k, s in scores.items())
        return sum(s["exact"] for s in scores.values()), text

    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00002)
    first = best_epoch = 0
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["digest"] != digest:
            raise ValueError(f"Data or settings changed since {checkpoint}")
        model.load_state_dict(state["current"])
        opt.load_state_dict(state["opt"])
        schedule.load_state_dict(state["schedule"])
        first, best_epoch, high, best = state["epoch"], state["best_epoch"], state["high"], state["best"]
        log(f"[{variant}] продолжаю после эпохи {first}/{epochs}")
    else:
        high, text = check()
        best = copy.deepcopy(model.state_dict())
        log(f"[{variant}] до обучения: {text}")
    for epoch in range(first, epochs):
        start = time.monotonic()
        torch.manual_seed(2012 + epoch)
        model.train()
        order = torch.randperm(len(x)).split(BATCH)
        for step, idx in enumerate(order, 1):
            pixels = augment(x[idx].float() / 255)
            if variant == "road":
                pixels = degrade(pixels)
            logits, target = model(pixels), y[idx]
            per_slot = nn.functional.cross_entropy(logits.transpose(1, 2), target, reduction="none")
            loss = 0.75 * per_slot.mean() + 0.25 * per_slot.amax(1).clamp(max=5).mean()
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if step % 20 == 0 or step == len(order):
                print(f"\r[{variant}] эпоха {epoch + 1}/{epochs}: {100 * step // len(order)}%", end="", flush=True)
        schedule.step()
        total, text = check()
        if total > high:
            high, best_epoch, best = total, epoch + 1, copy.deepcopy(model.state_dict())
        tmp = folder / "new.pt"
        torch.save({"current": model.state_dict(), "opt": opt.state_dict(), "schedule": schedule.state_dict(),
                    "epoch": epoch + 1, "best_epoch": best_epoch, "best": best, "high": high,
                    "digest": digest}, tmp)
        tmp.replace(checkpoint)
        minutes = (time.monotonic() - start) / 60
        print("\r", end="")
        log(f"[{variant}] эпоха {epoch + 1}/{epochs}: {text}; лучшая {best_epoch}; "
            f"{minutes:.1f} мин, осталось ~{minutes * (epochs - epoch - 1):.0f} мин")
    model.load_state_dict(best)
    meta = {"parent": str(PARENT), "variant": variant, "best_epoch": best_epoch, "train_count": len(x),
            "cache_sha256": digest, "seed": 2012, "pilot": pilot, "selection_views": 5,
            "source": "training/train_cnn_letters.py", "alphabet": ALPHABET}
    save_model(model, folder, data["val"], meta)
    cfg = json.loads((folder / "ocr.json").read_text("utf8"))
    (folder / "ocr-perspective.json").write_text(
        json.dumps({**cfg, "views": 5, "perspective_retry": True}, indent=2), "utf8")
    meta["val"] = {k: evaluate(model, v, True) for k, v in sets.items()}
    meta["test"] = {"old": evaluate(model, data["test"], True), "new": evaluate(model, letters["test"], True)}
    (folder / "result.json").write_text(json.dumps(meta, indent=2), "utf8")
    log(f"[{variant}] готово, лучшая эпоха {best_epoch}; вырезки test:",
        " ".join(f"{k} {s['exact']}/{s['count']}" for k, s in meta["test"].items()))
    return folder / "ocr-perspective.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true", help="Tiny run to check resume and export")
    args = parser.parse_args()
    torch.set_num_threads(2)
    from training.extra_views import prepare as views

    log(time.strftime("\n%Y-%m-%d %H:%M"), "Загружаю данные...")
    files = prepare()
    data, digest = load(args.pilot, views(args.pilot))
    letters = letters_data(files, args.pilot)
    digest += "".join(hashlib.sha256(p.read_bytes()).hexdigest() for p in (*files.values(), PARENT))
    log("Вырезок, старые + с новыми буквами:",
        ", ".join(f"{k} {len(data[k][0])}+{len(letters[k][0])}" for k in data))
    manifests = [train(v, data, letters, digest, args.pilot) for v in ("plain", "road")]
    if Path("local/dashcam-set/labels.json").exists():
        from benchmarks.dashcam_score import compare_ocr

        log("Кадры регистратора, часть для настройки, рамки размечены вручную:")
        for line in compare_ocr([Path("local/cnn-v4/ocr-perspective.json"), *manifests]):
            log(" ", line)
    log("ГОТОВО. Результаты в", LOG)


if __name__ == "__main__":
    main()
