"""Fine-tune the red transit reader on real plates (training/transit_data.py).

Starts from local/transit-v2, writes local/transit-v5. Each batch is four fifths real plates and
one fifth composed ones. The epoch is chosen on the real val split, clean and damaged. Plates whose
text occurs in val, in the test split or in our own labeled photos are removed from training.
Restarting resumes after the last finished epoch.

python -m training.train_transit_real [--epochs 8] [--steps 300] [--folder local/transit-v5]
"""
import argparse
import copy
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from training import transit_data
from training.train_cnn import evaluate, save_model
from training.train_cnn_big import BigReader, night, placement
from training.train_cnn_hard import augment
from training.train_cnn_letters import ALPHABET

PARENT, PLATES = Path("local/transit-v2/state.pt"), Path("local/transit-v2/plates-2.npz")
RESERVED = Path("local/transit-real/reserved.json")   # hashes of test and photo texts
BATCH, LR, SEED = 96, 0.0005, 15
CREDIT = ("AUTO.RIA Numberplate OCR UA-transit Dataset, Copyright 2024 ARS Online OU, "
          "https://nomeroff.net.ua/datasets/autoriaNumberplateOcrUa-transit-2024-04-04.zip , and AUTO.RIA Numberplate OCR "
          "UA Dataset, Copyright 2018-2025 ARS Online OU, "
          "https://nomeroff.net.ua/datasets/autoriaNumberplateOcrUa-2025-01-10.zip . CC BY 4.0 "
          "https://creativecommons.org/licenses/by/4.0/ . Real transit plates were inverted and resized; single symbols of "
          "ordinary plates were composed into synthetic transit plates. Fine-tuned from the ua-models-v4 transit OCR.")


def encode(texts):
    return torch.tensor([[ALPHABET.index(c) for c in t] for t in texts])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--folder", type=Path, default=Path("local/transit-v5"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.folder.mkdir(parents=True, exist_ok=True)
    journal = args.folder.with_suffix(".log")

    def log(*parts):
        text = " ".join(map(str, parts))
        print(text, flush=True)
        with journal.open("a", encoding="utf8") as f:
            f.write(text + "\n")

    rows, texts, _ = transit_data.load("val")
    val = torch.from_numpy(rows), encode(texts)
    reserved = set(json.loads(RESERVED.read_text("utf8"))) | {hashlib.sha256(t.encode()).hexdigest() for t in texts}
    rows, texts, _ = transit_data.load("train")
    keep = np.array([hashlib.sha256(t.encode()).hexdigest() not in reserved for t in texts])
    real = torch.from_numpy(rows[keep]), encode(texts[keep])
    with np.load(PLATES) as saved:
        made = torch.from_numpy(saved["train_x"]), torch.from_numpy(saved["train_y"])
    log(time.strftime("\n%Y-%m-%d %H:%M"), f"обучение {len(real[0])} настоящих (убрано {int((~keep).sum())} повторов), "
        f"искусственных {len(made[0])}, проверка {len(val[0])}")
    torch.manual_seed(5)
    hard = (night(placement(val[0].float() / 255, 1.0), 1.0) * 255).round().to(torch.uint8), val[1]
    model = BigReader()
    parent = torch.load(PARENT, map_location="cpu", weights_only=True)["best"]
    model.mask = parent["mask"].clone()
    model.load_state_dict(parent)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.02)
    digest = hashlib.sha256(real[0].numpy().tobytes() + PARENT.read_bytes()
                            + f"{args.epochs} {args.steps} {BATCH} {LR} {SEED}".encode()).hexdigest()
    checkpoint = args.folder / "state.pt"
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["digest"] != digest:
            raise SystemExit(f"Настройки или данные изменились. Переименуй папку {args.folder} и запусти снова.")
        model.load_state_dict(state["current"])
        opt.load_state_dict(state["opt"])
        first, high, best_epoch, best = (state[k] for k in ("epoch", "high", "best_epoch", "best"))
        log(f"Продолжаю после эпохи {first}/{args.epochs}")
    else:
        a, b = evaluate(model, val, True), evaluate(model, hard, True)
        first, high, best_epoch, best = 0, a["exact"] + b["exact"], 0, copy.deepcopy(model.state_dict())
        log(f"до обучения: настоящие {a['exact']}/{a['count']}, испорченные {b['exact']}/{b['count']}")
    total = args.epochs * args.steps
    for epoch in range(first, args.epochs):
        start = time.monotonic()
        torch.manual_seed(SEED + epoch)
        model.train()
        for step in range(args.steps):
            done = epoch * args.steps + step
            for group in opt.param_groups:
                group["lr"] = LR * min(1, (done + 1) / 60) * (.02 + .98 * .5 * (1 + math.cos(math.pi * done / total)))
            i, j = torch.randint(len(real[0]), (BATCH * 4 // 5,)), torch.randint(len(made[0]), (BATCH - BATCH * 4 // 5,))
            x, y = torch.cat([real[0][i], made[0][j]]), torch.cat([real[1][i], made[1][j]])
            pred = model(night(placement(augment(x.float() / 255), .4), .35))
            per_slot = nn.functional.cross_entropy(pred.transpose(1, 2), y, reduction="none")
            loss = .75 * per_slot.mean() + .25 * per_slot.amax(1).clamp(max=5).mean()
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            if step % 10 == 9:
                spent = (time.monotonic() - start) / 60
                print(f"\rэпоха {epoch + 1}/{args.epochs}: {100 * (step + 1) // args.steps}%, "
                      f"до конца эпохи ~{spent * (args.steps - step - 1) / (step + 1):.0f} мин   ", end="", flush=True)
        a, b = evaluate(model, val, True), evaluate(model, hard, True)
        if a["exact"] + b["exact"] > high:
            high, best_epoch, best = a["exact"] + b["exact"], epoch + 1, copy.deepcopy(model.state_dict())
        tmp = args.folder / "new.pt"
        torch.save({"current": model.state_dict(), "opt": opt.state_dict(), "epoch": epoch + 1, "high": high,
                    "best_epoch": best_epoch, "best": best, "digest": digest}, tmp)
        tmp.replace(checkpoint)
        minutes = (time.monotonic() - start) / 60
        print("\r", end="")
        log(f"эпоха {epoch + 1}/{args.epochs}: настоящие {a['exact']}/{a['count']}, испорченные {b['exact']}/{b['count']}; "
            f"лучшая {best_epoch}; {minutes:.1f} мин, осталось ~{minutes * (args.epochs - epoch - 1):.0f} мин")
    model.load_state_dict(best)
    save_model(model, args.folder, val, {"source": "training/train_transit_real.py", "slots": "DDLLDDDD", "alphabet": ALPHABET,
                                         "dataset": CREDIT, "best_epoch": best_epoch, "train_count": len(real[0]), "seed": SEED})
    cfg = json.loads((args.folder / "ocr.json").read_text("utf8"))
    (args.folder / "ocr-perspective.json").write_text(json.dumps({**cfg, "views": 5, "perspective_retry": True}, indent=2), "utf8")
    log("ГОТОВО. Результаты в", journal)


if __name__ == "__main__":
    main()
