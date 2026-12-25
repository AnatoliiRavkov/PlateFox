"""Train a larger plate detector on the CC BY 4.0 archive only (local/detection-v2).

Starts as an exact copy of local/detection-v2/full (see detector_large.py). Averaged weights are
evaluated and kept. Models are compared at the number of extra boxes the current detector gives on
val, not at a fixed threshold; the exported score is shifted so that the working threshold stays 0.4.
Restarting resumes after the last finished epoch.

python -m training.train_detector_large [--size s|m|l] [--epochs 26] [--steps 400]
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

from platefox.detector import iou, nms
from platefox.types import Detection
from training.detector_large import SIZES, Large
from training.fit_corners import CREDIT
from training.train_detector import Inference, batches, low_light, objective, splits
from training.train_detector_new import (
    OLD,
    PARENT,
    augment,
    blocks,
    drop_similar,
    export,
    session,
)

SEED, LR_OLD, LR_NEW, DECAY, CLEAN = 97, .0003, .002, .998, 4


def collect(run, files):
    """Label count and sorted (score, correct) of all boxes, matched one to one at IoU 0.5."""
    total, found = 0, []
    for x, groups in batches(files):
        for rows, quads in zip(run(x), groups, strict=True):
            total += len(quads)
            left = [np.r_[q.min(0), q.max(0)] for q in quads]
            boxes = nms([Detection(tuple(r[:4].clip(0, x.shape[-1])), float(r[4])) for r in rows if r[4] >= .05], .45)
            for d in boxes:
                overlap = [iou(d.bbox, q) for q in left]
                good = bool(overlap and max(overlap) >= .5)
                if good:
                    left.pop(int(np.argmax(overlap)))
                found.append((d.confidence, good))
    return total, sorted(found, key=lambda p: -p[0])


def at_extra(found, budget):
    """Correct boxes and score threshold when at most ``budget`` extra boxes are allowed."""
    extra = hits = 0
    for score, good in found:
        if not good:
            if extra == budget:
                return hits, score
            extra += 1
        hits += good
    return hits, .05


def summary(result, budget):
    """Best F1 over thresholds, and hits at half, equal and double the number of extra boxes."""
    total, found = result
    good = np.cumsum([g for _, g in found])
    f1 = float((2 * good / (total + np.arange(1, len(good) + 1))).max()) if len(good) else 0.
    return {"labels": total, "best_f1": f1,
            "found_at_extra": {str(b): at_extra(found, b)[0] for b in (budget // 2, budget, 2 * budget)}}


def extras(found, threshold=.4):
    return sum(not good for score, good in found if score >= threshold)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", choices=SIZES, default="m")
    parser.add_argument("--epochs", type=int, default=26)
    parser.add_argument("--steps", type=int, default=400, help="Training batches per epoch")
    parser.add_argument("--folder", type=Path)
    parser.add_argument("--check", type=Path, default=Path("D:/platefox-detection"),
                        help="Newer frames, only for the final comparison, never for training")
    parser.add_argument("--val-blocks", type=int, help="Trial runs: use only the first val blocks")
    args = parser.parse_args()
    folder = args.folder or Path(f"local/detection-v4-{args.size}")
    folder.mkdir(parents=True, exist_ok=True)
    journal = folder.with_suffix(".log")
    torch.set_num_threads(2)
    cv2.setNumThreads(1)

    def log(*parts):
        text = " ".join(map(str, parts))
        print(text, flush=True)
        with journal.open("a", encoding="utf8") as f:
            f.write(text + "\n")

    print("Проверяю данные, это несколько минут...", flush=True)
    files, cache = splits({s: blocks(OLD, s) for s in ("test_wog", "val", "train")})
    val = files["val"][:args.val_blocks]
    count = {k: sum(len(keep) for _, keep in files[k]) for k in ("train", "val", "test_wog")}
    source = (PARENT / "state.pt").read_bytes()
    parent = torch.load(PARENT / "state.pt", map_location="cpu", weights_only=True)["selection"][3]
    digest = hashlib.sha256(source + json.dumps([cache, args.size, args.epochs, args.steps, len(val), LR_OLD, LR_NEW,
                                                 DECAY, CLEAN, SEED]).encode()).hexdigest()
    torch.manual_seed(SEED)
    model = Large(args.size)
    added = model.start_from(parent)
    mean = copy.deepcopy(model)
    opt = torch.optim.AdamW([
        {"params": [p for k, p in model.named_parameters() if k not in added], "peak": LR_OLD},
        {"params": [p for k, p in model.named_parameters() if k in added], "peak": LR_NEW}], lr=LR_OLD, weight_decay=.01)
    log(time.strftime("\n%Y-%m-%d %H:%M"), f"размер {args.size}, кадры", count)

    def score(net):
        infer = Inference(net).eval()
        with torch.no_grad():
            return collect(lambda x: infer(x).numpy(), val)

    checkpoint = folder / "state.pt"
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["digest"] != digest:
            raise SystemExit(f"Настройки или данные изменились. Переименуй папку {folder} и запусти снова.")
        model.load_state_dict(state["current"])
        mean.load_state_dict(state["mean"])
        opt.load_state_dict(state["opt"])
        first, budget, high, best_epoch, best = (state[k] for k in ("epoch", "budget", "high", "best_epoch", "best"))
        log(f"Продолжаю после эпохи {first}/{args.epochs}")
    else:
        result = score(mean)
        budget = extras(result[1])
        start = summary(result, budget)
        first, high, best_epoch, best = 0, start["best_f1"], 0, copy.deepcopy(mean.state_dict())
        log(f"до обучения: найдено {start['found_at_extra'][str(budget)]}/{start['labels']} при {budget} лишних, F1 {high:.4f}")

    steps = min(args.steps, len(files["train"]))
    for epoch in range(first, args.epochs):
        begin = time.monotonic()
        torch.manual_seed(SEED + epoch)
        rng = np.random.default_rng(SEED + epoch)
        model.train()
        chosen = [files["train"][k] for k in rng.choice(len(files["train"]), steps, replace=False)]
        for step, (x, labels) in enumerate(batches(chosen, rng)):
            now = epoch * steps + step
            rate = min(1, (now + 1) / 200) * (.03 + .97 * .5 * (1 + math.cos(math.pi * now / (args.epochs * steps))))
            for group in opt.param_groups:
                group["lr"] = group["peak"] * rate
            # The last epochs see frames as they are, without zoom and inverted plates.
            if epoch < args.epochs - CLEAN and rng.random() < .5:
                x, labels = augment(x, labels, rng)
            loss = objective(model(low_light(x)), labels)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            opt.step()
            keep = min(DECAY, (now + 1) / (now + 10))
            with torch.no_grad():
                for a, b in zip(mean.state_dict().values(), model.state_dict().values(), strict=True):
                    if a.is_floating_point():
                        a.lerp_(b, 1 - keep)
                    else:
                        a.copy_(b)
            if step % 10 == 9:
                spent = (time.monotonic() - begin) / 60
                print(f"\rэпоха {epoch + 1}/{args.epochs}: {100 * (step + 1) // steps}%, "
                      f"до конца эпохи ~{spent * (steps - step - 1) / (step + 1):.0f} мин   ", end="", flush=True)
        now = summary(score(mean), budget)
        if now["best_f1"] > high:
            high, best_epoch, best = now["best_f1"], epoch + 1, copy.deepcopy(mean.state_dict())
        tmp = folder / "new.pt"
        torch.save({"current": model.state_dict(), "mean": mean.state_dict(), "opt": opt.state_dict(), "epoch": epoch + 1,
                    "budget": budget, "high": high, "best_epoch": best_epoch, "best": best, "digest": digest}, tmp)
        tmp.replace(checkpoint)
        minutes = (time.monotonic() - begin) / 60
        print("\r", end="")
        log(f"эпоха {epoch + 1}/{args.epochs}: найдено {now['found_at_extra'][str(budget)]}/{now['labels']} "
            f"при {budget} лишних, F1 {now['best_f1']:.4f}; лучшая {best_epoch}; "
            f"{minutes:.1f} мин, осталось ~{minutes * (args.epochs - epoch - 1):.0f} мин")

    print("Сохраняю и сравниваю со старой моделью...", flush=True)
    mean.load_state_dict(best)
    _, threshold = at_extra(score(mean)[1], budget)
    threshold = min(max(threshold, .05), .95)
    with torch.no_grad():
        mean.head[-1].bias[0] += math.log(.4 / .6) - math.log(threshold / (1 - threshold))
    run = export(mean, folder, files["val"], {
        "dataset": CREDIT, "best_epoch": best_epoch, "frames": count, "network": f"Large {args.size}",
        "original_threshold": threshold, "parent_sha256": hashlib.sha256(source).hexdigest(), "cache_sha256": digest})
    manifest = folder / "detector.json"
    cfg = json.loads(manifest.read_text("utf8")) | {"source": "training/train_detector_large.py", "seed": SEED}
    manifest.write_text(json.dumps(cfg, indent=2), "utf8")
    (folder / "ATTRIBUTION.txt").write_text(CREDIT, "utf8")
    parts = {"val": val}
    if args.check.is_dir():
        fresh, _ = splits({"test_wog": blocks(args.check, "new_val"), "val": [], "train": []})
        parts["new_val"], _ = drop_similar(fresh["test_wog"], files["train"] + files["test_wog"] + files["val"])
    report = {}
    for name, part in parts.items():
        if not part:
            continue
        old, new = collect(session(PARENT / "detector.onnx"), part), collect(run, part)
        allowed = extras(old[1])
        report[name] = {"old": summary(old, allowed), "new": summary(new, allowed),
                        "new_extra_at_0.4": extras(new[1])}
        for who in ("old", "new"):
            r = report[name][who]
            log(f"{name} {who}: найдено {r['found_at_extra'][str(allowed)]}/{r['labels']} при {allowed} лишних, F1 {r['best_f1']:.4f}")
    (folder / "result.json").write_text(json.dumps(report, indent=2), "utf8")
    log("ГОТОВО. Результаты в", journal)


if __name__ == "__main__":
    main()
