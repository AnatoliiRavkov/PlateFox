"""Reader for red Ukrainian transit plates: 12 AB 3456 or T1 AB 2345.

No labeled red plates are available, so training plates are composed: single glyphs are cut
from real one-line AUTO.RIA crops and moved to the transit layout. At run time the library
inverts red crops, so white symbols become dark as on an ordinary plate. Starts from
local/cnn-v8, writes local/transit-v2. Glyphs for validation come from the AUTO.RIA val split.
Restarting resumes after the last finished epoch. Other models are never modified.

python -m training.train_transit --sheet sheet.png   # look at composed plates
python -m training.train_transit                     # train
"""
import argparse
import copy
import hashlib
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from training.train_cnn import CREDIT, evaluate, load, save_model
from training.train_cnn_big import BigReader, night, placement
from training.train_cnn_hard import augment
from training.train_cnn_letters import ALPHABET, letters_data, prepare

# local/transit holds the first model (ua-models-v3), which allowed only digits in the first position.
FOLDER, LOG = Path("local/transit-v2"), Path("local/transit-v2.log")
PARENT = Path("local/cnn-v8/state.pt")
EPOCHS, STEPS, BATCH, LR, SEED = 8, 200, 96, 0.0008, 14
# Centers of the eight symbols and their heights, as fractions of the plate, from a real plate.
CENTERS = np.array([.165, .237, .365, .485, .636, .724, .825, .914])
TALL, SMALL = .74, .54


def log(*parts):
    text = " ".join(map(str, parts))
    print(text, flush=True)
    with LOG.open("a", encoding="utf8") as f:
        f.write(text + "\n")


def glyphs(images, labels):
    """Cut symbols out of crops where exactly eight separate dark columns are visible."""
    bank = {i: [] for i in range(len(ALPHABET))}
    for x, row in zip(images, labels):
        ink = x.astype(np.float32) / 255
        dark = (ink[4:20] > .45).sum(0) >= 2
        edges = np.flatnonzero(np.diff(np.r_[0, dark.astype(int), 0])).reshape(-1, 2)
        runs = [(a, b) for a, b in edges if b - a >= 2]
        if len(runs) != 8 or max(b - a for a, b in runs) > 17 or min(b - a for a, b in runs[2:6]) < 3:
            continue
        for k, (a, b) in enumerate(runs):
            part = ink[:, max(0, a - 1):b + 1]
            lines = np.flatnonzero((part > .45).any(1))
            top, bottom = lines[0], lines[-1] + 1
            if 13 <= bottom - top <= 21 and top > 0 and bottom < 24:
                bank[int(row[k])].append(part[max(0, top - 1):bottom + 1])
    return bank


def compose(bank, rng):
    """One transit plate, 128x24, dark ink = 1, before augmentation."""
    H, W = 48, 256
    canvas = np.zeros((H, W), np.float32) + rng.uniform(0, .22)
    first = ALPHABET.index("T") if rng.random() < .6 else rng.integers(12, 22)
    text = [first, rng.integers(12, 22), *rng.choice([i for i, c in enumerate(ALPHABET) if c.isalpha() and bank[i]], 2), *rng.integers(12, 22, 4)]
    tall, small, base = TALL * rng.uniform(.92, 1.08), SMALL * rng.uniform(.9, 1.12), rng.uniform(.83, .9)
    stretch = rng.uniform(.9, 1.1)
    if rng.random() < .85:   # the blue band turns light after inversion, with the flag and UA on it
        left, right = round(.03 * W), round(.115 * W)
        canvas[:, left:right] = rng.uniform(0, .1)
        flag = cv2.resize(rng.uniform(.2, 1, (2, 3)).astype(np.float32), (right - left - 4, 8))
        canvas[4:12, left + 2:right - 2] = flag * rng.uniform(.3, 1)
        mark = np.zeros((H, W), np.uint8)
        cv2.putText(mark, "UA", (left + 1, H - 9), cv2.FONT_HERSHEY_SIMPLEX, .32, 255, 1, cv2.LINE_AA)
        np.maximum(canvas, mark / np.float32(255) * np.float32(rng.uniform(.3, 1)), out=canvas)
        canvas[:, max(0, left - 2):left] = rng.uniform(0, 1)
    for k, symbol in enumerate(text):
        part = bank[symbol][rng.integers(len(bank[symbol]))]
        h = round((small if k < 2 else tall) * H * part.shape[0] / max(1, part.shape[0] - 2))
        # A source pixel is as wide in the source plate as in the target: only the height changes.
        w = max(4, round(part.shape[1] * 2 * stretch * (h / (part.shape[0] * 2)) ** (1 if k < 2 else .5)))
        glyph = cv2.resize(part, (w, h), interpolation=cv2.INTER_CUBIC).clip(0, 1)
        x = round((CENTERS[k] + rng.normal(0, .004)) * W - w / 2)
        y = round(base * H + rng.normal(0, .5)) - h + 2
        x, y = min(max(0, x), W - w), max(0, min(y, H - h))
        area = canvas[y:y + h, x:x + w]
        np.maximum(area, glyph, out=area)
    if rng.random() < .5:
        cv2.rectangle(canvas, (2, 1), (W - 3, H - 2), rng.uniform(.2, .9), 1)
    out = cv2.resize(canvas, (128, 24), interpolation=cv2.INTER_AREA)
    return np.rint(out.clip(0, 1) * 255).astype(np.uint8), text


def plates(bank, n, seed):
    rng = np.random.default_rng(seed)
    made = [compose(bank, rng) for _ in range(n)]
    return torch.from_numpy(np.stack([x for x, _ in made])[:, None]), torch.tensor(np.array([t for _, t in made]))


def compose_all(path):
    """Build both sets once. The AUTO.RIA crops need far more memory than training itself."""
    data, _ = load(False)
    letters = letters_data(prepare(), False)
    banks = {}
    for split, n in (("train", 30000), ("val", None)):
        xs = torch.cat([data[split][0][:n], letters[split][0]])[:, 0].numpy()
        banks[split] = glyphs(xs, torch.cat([data[split][1][:n], letters[split][1]]).tolist())
        log(f"символов {split}:", " ".join(f"{ALPHABET[i]}{len(v)}" for i, v in banks[split].items()))
    train, val = plates(banks["train"], 24000, 1), plates(banks["val"], 1500, 2)
    tmp = path.with_name("new.npz")
    np.savez(tmp, train_x=train[0], train_y=train[1], val_x=val[0], val_y=val[1])
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sheet", type=Path)
    parser.add_argument("--prepare", action="store_true", help="Only compose the plates and exit")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    args = parser.parse_args()
    torch.set_num_threads(2)
    FOLDER.mkdir(parents=True, exist_ok=True)
    log(time.strftime("\n%Y-%m-%d %H:%M"), "Загружаю данные...")
    cache = FOLDER / "plates-2.npz"   # raise the number after changing glyphs() or compose()
    if not cache.exists():
        compose_all(cache)
        log("Искусственные номера готовы.")
        if args.prepare:
            return
    with np.load(cache) as saved:
        train, val = [tuple(torch.from_numpy(saved[f"{s}_{k}"]) for k in "xy") for s in ("train", "val")]
    torch.manual_seed(5)
    hard = ((night(placement(val[0].float() / 255, 1.0), 1.0) * 255).round().to(torch.uint8), val[1])
    if args.sheet:
        x = torch.cat([train[0][:24], (night(placement(augment(train[0][24:48].float() / 255))) * 255).to(torch.uint8)])[:, 0].numpy()
        rows = [np.hstack([cv2.resize(255 - p, (320, 60)) for p in x[i:i + 4]]) for i in range(0, 48, 4)]
        cv2.imwrite(str(args.sheet), np.vstack(rows))
        return
    model = BigReader()
    model.load_state_dict(torch.load(PARENT, map_location="cpu", weights_only=True)["best"])
    letter = model.mask[0].clone()
    model.mask = model.mask[[2, 2, 0, 0, 2, 2, 2, 2]].clone()
    model.mask[0, ALPHABET.index("T")] = letter[ALPHABET.index("T")]   # T5 CA 1234 as well as 12 CA 1234
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.02)
    digest = hashlib.sha256(train[0].numpy().tobytes() + PARENT.read_bytes()
                            + f"{args.epochs} {STEPS} {BATCH} {LR} {SEED}".encode()).hexdigest()
    checkpoint = FOLDER / "state.pt"
    first, high, best_epoch, best = 0, -1, 0, None
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["digest"] != digest:
            raise SystemExit(f"Настройки изменились. Переименуй папку {FOLDER} и запусти снова.")
        model.load_state_dict(state["current"])
        opt.load_state_dict(state["opt"])
        first, high, best_epoch, best = (state[k] for k in ("epoch", "high", "best_epoch", "best"))
        log(f"Продолжаю после эпохи {first}/{args.epochs}")
    total = args.epochs * STEPS
    for epoch in range(first, args.epochs):
        start = time.monotonic()
        torch.manual_seed(SEED + epoch)
        model.train()
        for step in range(STEPS):
            done = epoch * STEPS + step
            for group in opt.param_groups:
                group["lr"] = LR * min(1, (done + 1) / 40) * (.02 + .98 * .5 * (1 + math.cos(math.pi * done / total)))
            i = torch.randint(len(train[0]), (BATCH,))
            pred = model(night(placement(augment(train[0][i].float() / 255)), .5))
            per_slot = nn.functional.cross_entropy(pred.transpose(1, 2), train[1][i], reduction="none")
            loss = .75 * per_slot.mean() + .25 * per_slot.amax(1).clamp(max=5).mean()
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            if step % 10 == 9:
                spent = (time.monotonic() - start) / 60
                print(f"\rэпоха {epoch + 1}/{args.epochs}: {100 * (step + 1) // STEPS}%, "
                      f"до конца эпохи ~{spent * (STEPS - step - 1) / (step + 1):.0f} мин   ", end="", flush=True)
        a, b = evaluate(model, val, True), evaluate(model, hard, True)
        if a["exact"] + b["exact"] > high:
            high, best_epoch, best = a["exact"] + b["exact"], epoch + 1, copy.deepcopy(model.state_dict())
        tmp = FOLDER / "new.pt"
        torch.save({"current": model.state_dict(), "opt": opt.state_dict(), "epoch": epoch + 1, "high": high,
                    "best_epoch": best_epoch, "best": best, "digest": digest}, tmp)
        tmp.replace(checkpoint)
        minutes = (time.monotonic() - start) / 60
        print("\r", end="")
        log(f"эпоха {epoch + 1}/{args.epochs}: составленные {a['exact']}/{a['count']}, испорченные {b['exact']}/{b['count']}; "
            f"лучшая {best_epoch}; {minutes:.1f} мин, осталось ~{minutes * (args.epochs - epoch - 1):.0f} мин")
    model.load_state_dict(best)
    save_model(model, FOLDER, val, {"source": "training/train_transit.py", "slots": "DDLLDDDD", "alphabet": ALPHABET,
                                    "dataset": CREDIT + " Glyphs moved to the transit plate layout.",
                                    "best_epoch": best_epoch, "train_count": len(train[0]), "seed": SEED})
    cfg = json.loads((FOLDER / "ocr.json").read_text("utf8"))
    (FOLDER / "ocr-perspective.json").write_text(json.dumps({**cfg, "views": 5, "perspective_retry": True}, indent=2), "utf8")
    log("ГОТОВО. Результаты в", LOG)


if __name__ == "__main__":
    main()
