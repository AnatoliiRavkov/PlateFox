"""Train a one-line reader for Polish plates (training/pl_data.py).

Polish plates have 4 to 8 symbols and all Latin letters, so the fixed eight slots of the Ukrainian
readers do not fit: this network gives 32 steps and is decoded with CTC, which the library already
supports. The encoder starts from local/cnn-v8. Other countries share the letters and digits; they
fill part of every batch. The epoch is chosen on Polish validation plates, clean and damaged. Texts
of validation and test plates are removed from training. The test split is only read by --test.
Restarting resumes after the last finished epoch. Other models are never modified.

python -m training.train_pl [--epochs 14] [--steps 400] [--folder local/pl-v1]
python -m training.train_pl --test      # once, after the model is chosen
"""
import argparse
import copy
import hashlib
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from training import pl_data
from training.train_cnn import save_model
from training.train_cnn_big import Block, conv, night, placement
from training.train_cnn_hard import augment

ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_"
BLANK = len(ALPHABET) - 1
PARENT = Path("local/cnn-v8/state.pt")
BATCH, POLISH, LR, SEED = 96, 40, 0.0015, 16
CREDIT = ("AUTO.RIA Numberplate OCR EU Dataset, Copyright 2018-2023 ARS Online OU, " + pl_data.URL
          + " , and, through the initial weights, AUTO.RIA Numberplate OCR UA Dataset, Copyright 2018-2025 ARS Online OU, "
          "https://nomeroff.net.ua/datasets/autoriaNumberplateOcrUa-2025-01-10.zip . CC BY 4.0 "
          "https://creativecommons.org/licenses/by/4.0/ . Images were resized and normalized.")


class StepReader(nn.Module):
    """The v8 encoder with twice the horizontal steps and a CTC head."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            conv(1, 24), nn.ReLU(),
            conv(24, 32, 2), nn.ReLU(), Block(32),
            conv(32, 64, 2), nn.ReLU(), Block(64),
            conv(64, 128, (2, 1)), nn.ReLU(), Block(128), Block(128))
        self.head = nn.Sequential(
            nn.Conv2d(128, 192, 3, padding=(0, 1), bias=False), nn.BatchNorm2d(192), nn.ReLU(),
            nn.Conv2d(192, 192, (1, 5), padding=(0, 2)), nn.ReLU(), nn.Dropout(0.2),
            nn.Conv2d(192, len(ALPHABET), 1))

    def forward(self, x):
        return self.head(self.features(x)).squeeze(2).transpose(1, 2)


def encode(texts):
    return [torch.tensor([ALPHABET.index(c) for c in t]) for t in texts]


@torch.no_grad()
def read(net, x):
    """Greedy CTC over the five shifted views used by the library."""
    net.eval()
    out = []
    for batch in x.split(64):
        padded = nn.functional.pad(batch.float() / 255, (2, 2, 1, 1), mode="replicate")
        views = [(net(padded[:, :, j:j + 24, i:i + 128]).softmax(-1) + 1e-10).log()
                 for i, j in ((2, 1), (0, 1), (4, 1), (2, 0), (2, 2))]
        for row in torch.stack(views).mean(0).argmax(-1):
            row = torch.unique_consecutive(row)
            out.append("".join(ALPHABET[k] for k in row[row != BLANK].tolist()))
    return out


def exact(net, x, texts):
    return sum(a == b for a, b in zip(read(net, x), texts, strict=True))


def held(text):
    """A tenth of the Polish training texts joins the small official validation split."""
    return int(hashlib.sha256(text.encode()).hexdigest(), 16) % 10 == 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--folder", type=Path, default=Path("local/pl-v1"))
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--time", type=int, help="Time this many training steps and exit without saving")
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.folder.mkdir(parents=True, exist_ok=True)
    journal = args.folder.with_suffix(".log")
    checkpoint = args.folder / "state.pt"
    model = StepReader()

    def log(*parts):
        text = " ".join(map(str, parts))
        print(text, flush=True)
        with journal.open("a", encoding="utf8") as f:
            f.write(text + "\n")

    if args.test:
        rows, texts, _ = pl_data.load("test")
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["best"])
        log(f"проверочные польские номера: {exact(model, torch.from_numpy(rows), texts)}/{len(texts)}")
        return
    vx, vt, vc = pl_data.load("val")
    x, t, c = pl_data.load("train")
    banned = {v[0] for s in ("val", "test") for v in pl_data.notes(None, s).values()}
    polish = np.isin(c, ("pl", "pl?"))
    late = np.array([held(s) for s in t]) & (c == "pl") & ~np.isin(t, list(banned))
    later = set(t[late].tolist())
    free = ~np.isin(t, list(banned | later))
    val = torch.from_numpy(np.concatenate([vx[vc == "pl"], x[late]])), np.concatenate([vt[vc == "pl"], t[late]])
    other = torch.from_numpy(vx[vc != "pl"][:600]), vt[vc != "pl"][:600]
    mine, rest = np.flatnonzero(polish & free), np.flatnonzero(~polish & free)
    x, y = torch.from_numpy(x), encode(t)
    log(time.strftime("\n%Y-%m-%d %H:%M"), f"обучение: польских {len(mine)}, других стран {len(rest)}; "
        f"подбор: польских {len(val[1])}, других {len(other[1])}")
    torch.manual_seed(5)
    hard = (night(placement(val[0].float() / 255, 1.0), 1.0) * 255).round().to(torch.uint8), val[1]
    parent = torch.load(PARENT, map_location="cpu", weights_only=True)["best"]
    model.features.load_state_dict({k[9:]: v for k, v in parent.items() if k.startswith("features.")})
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.02)
    digest = hashlib.sha256(x.numpy().tobytes() + "".join(t).encode() + PARENT.read_bytes()
                            + f"{args.epochs} {args.steps} {BATCH} {POLISH} {LR} {SEED}".encode()).hexdigest()
    first, high, best_epoch, best = 0, -1, 0, None
    if checkpoint.exists() and not args.time:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["digest"] != digest:
            raise SystemExit(f"Настройки или данные изменились. Переименуй папку {args.folder} и запусти снова.")
        model.load_state_dict(state["current"])
        opt.load_state_dict(state["opt"])
        first, high, best_epoch, best = (state[k] for k in ("epoch", "high", "best_epoch", "best"))
        log(f"Продолжаю после эпохи {first}/{args.epochs}")
    total = args.epochs * args.steps
    for epoch in range(first, args.epochs):
        start = time.monotonic()
        torch.manual_seed(SEED + epoch)
        model.train()
        for step in range(args.steps):
            done = epoch * args.steps + step
            for group in opt.param_groups:
                group["lr"] = LR * min(1, (done + 1) / 150) * (.02 + .98 * .5 * (1 + math.cos(math.pi * done / total)))
            i = np.concatenate([mine[torch.randint(len(mine), (POLISH,))], rest[torch.randint(len(rest), (BATCH - POLISH,))]])
            sizes = torch.tensor([len(y[k]) for k in i])
            logits = model(night(placement(augment(x[i].float() / 255), .5), .4)).log_softmax(-1).transpose(0, 1)
            loss = nn.functional.ctc_loss(logits, torch.cat([y[k] for k in i]), torch.full((len(i),), logits.shape[0]),
                                          sizes, blank=BLANK)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            if step % 10 == 9:
                spent = (time.monotonic() - start) / 60
                print(f"\rэпоха {epoch + 1}/{args.epochs}: {100 * (step + 1) // args.steps}%, ошибка {loss.item():.3f}, "
                      f"до конца эпохи ~{spent * (args.steps - step - 1) / (step + 1):.0f} мин   ", end="", flush=True)
            if args.time and step + 1 >= args.time:
                print(f"\n{args.time} шагов: {time.monotonic() - start:.0f} с")
                return
        a, b, o = exact(model, *val), exact(model, *hard), exact(model, *other)
        if a + b > high:
            high, best_epoch, best = a + b, epoch + 1, copy.deepcopy(model.state_dict())
        tmp = args.folder / "new.pt"
        torch.save({"current": model.state_dict(), "opt": opt.state_dict(), "epoch": epoch + 1, "high": high,
                    "best_epoch": best_epoch, "best": best, "digest": digest}, tmp)
        tmp.replace(checkpoint)
        minutes = (time.monotonic() - start) / 60
        print("\r", end="")
        log(f"эпоха {epoch + 1}/{args.epochs}: польские {a}/{len(val[1])}, испорченные {b}/{len(val[1])}, "
            f"другие страны {o}/{len(other[1])}; лучшая {best_epoch}; {minutes:.1f} мин, "
            f"осталось ~{minutes * (args.epochs - epoch - 1):.0f} мин")
    model.load_state_dict(best)
    save_model(model, args.folder, val, {
        "source": "training/train_pl.py", "decoder": "ctc", "slots": "", "alphabet": ALPHABET, "pad": "_",
        "dataset": CREDIT, "views": 5, "perspective_retry": True, "best_epoch": best_epoch,
        "train_count": len(mine) + len(rest), "seed": SEED})
    log("ГОТОВО. Результаты в", journal)


if __name__ == "__main__":
    main()
