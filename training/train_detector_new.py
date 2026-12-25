"""Fine-tune the plate detector on the old archive plus the new 2026-06-04 frames.

Starts from local/detection-v2/full, same network, same speed. Added augmentation: random zoom, and
light text on a dark plate (red transit plates look like that in grayscale). The epoch is chosen on
the old val split. Every tenth block of new frames is never trained on and only used for the final
comparison with the current detector. An epoch here is 300 batches, one third of them new frames.
Restarting resumes after the last finished epoch.

python -m training.train_detector_new [--new D:/platefox-detection] [--old-only] [--epochs 16]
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
import onnx
import onnxruntime as ort
import torch

from training.detector_new import URL
from training.fit_corners import CREDIT
from training.train_detector import (
    Inference,
    Joint,
    batches,
    evaluate,
    low_light,
    objective,
    splits,
)

OLD, PARENT = Path("local/detection-v2"), Path("local/detection-v2/full")
SEED, LR, SIDE = 91, 0.0005, 512


def blocks(folder, split):
    return sorted(folder.glob(f"{split}-*.npz"), key=lambda p: int(p.stem.split("-")[-1]))


def tiny(images):
    """Contrast-free 16x16 copies for finding near duplicates."""
    x = np.stack([cv2.resize(i, (16, 16), interpolation=cv2.INTER_AREA).ravel() for i in images]).astype(np.float32)
    x -= x.mean(1, keepdims=True)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6)


def drop_similar(files, reference):
    """Remove frames that look like a frame of the reference files."""
    if not files or not reference:
        return files, 0
    seen = []
    for path, keep in reference:
        with np.load(path) as d:
            seen.append(tiny(d["images"][keep]))
    seen, out, dropped = np.concatenate(seen), [], 0
    for path, keep in files:
        with np.load(path) as d:
            same = (tiny(d["images"][keep]) @ seen.T).max(1) > .985
        left = [k for k, s in zip(keep, same, strict=True) if not s]
        dropped += len(keep) - len(left)
        if left:
            out.append((path, left))
    return out, dropped


def augment(x, labels, rng):
    """Zoom whole frames and turn some plates into light text on a dark background, in place."""
    for i, quads in enumerate(labels):
        image = x[i, 0].numpy()
        for q in quads:
            if rng.random() < .07:
                mask = np.zeros(image.shape, np.uint8)
                cv2.fillConvexPoly(mask, np.round(q).astype(np.int32), 1)
                part = mask.astype(bool)
                if image[part].mean() > .4:
                    image[part] = .12 + (1 - image[part]) * rng.uniform(.5, .85)
        if rng.random() > .6:
            continue
        s = math.exp(rng.uniform(-.6, .5))
        cx, cy = (rng.uniform(.3, .7, 2) * SIDE) if s < 1 or not len(quads) else quads[rng.integers(len(quads))].mean(0)
        shift = np.float32([SIDE / 2, SIDE / 2]) * (1 if s < 1 else rng.uniform(.6, 1.4, 2)) - s * np.float32([cx, cy])
        moved = quads * s + shift
        inside = ((moved >= 1) & (moved <= SIDE - 2)).all((1, 2))
        outside = (moved.max(1) < 0).any(1) | (moved.min(1) > SIDE - 1).any(1)
        if not (inside | outside).all() or (inside.any() and np.ptp(moved[inside], axis=1).min() < 4):
            continue
        matrix = np.float32([[s, 0, shift[0]], [0, s, shift[1]]])
        x[i, 0] = torch.from_numpy(cv2.warpAffine(image, matrix, (SIDE, SIDE), borderValue=114 / 255,
                                                  flags=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR))
        labels[i] = moved[inside].astype(np.float32)
    return x, labels


def export(model, folder, files, info):
    """Write the ONNX file, compare it with PyTorch and write the manifest."""
    infer = Inference(model).eval()
    path = folder / "detector.onnx"
    torch.onnx.export(infer, torch.zeros(2, 1, SIDE, SIDE), path, opset_version=17, dynamo=False,
                      input_names=["image"], output_names=["detections"],
                      dynamic_axes={"image": {0: "N"}, "detections": {0: "N"}})
    onnx.checker.check_model(str(path))
    run = session(path)
    sample = next(batches(files))[0][:4]
    with torch.no_grad():
        reference = infer(sample).numpy()
    actual, sure = run(sample), reference[:, :, 4] >= .4
    np.testing.assert_allclose(actual[:, :, 4], reference[:, :, 4], atol=1e-4)
    np.testing.assert_allclose(actual[sure], reference[sure], atol=.01)
    cfg = json.loads((PARENT / "detector.json").read_text("utf8"))
    cfg.update(info, file=path.name, source="training/train_detector_new.py", pilot=False, seed=SEED,
               license="Local experiment, review before distribution", sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    (folder / "detector.json").write_text(json.dumps(cfg, indent=2), "utf8")
    return run


def session(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    net = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    return lambda x: net.run(None, {"image": x.numpy()})[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--new", type=Path, default=Path("local/detection-new"))
    parser.add_argument("--old-only", action="store_true", help="Train only on the CC BY 4.0 archive")
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--folder", type=Path)
    parser.add_argument("--steps", type=int, default=300, help="Training batches per epoch")
    args = parser.parse_args()
    folder = args.folder or Path("local/detection-v3-old" if args.old_only else "local/detection-v3")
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
    files, _ = splits({s: blocks(OLD, s) for s in ("test_wog", "val", "train")})
    held = files["test_wog"] + files["val"]
    fresh, _ = splits({"test_wog": blocks(args.new, "new_val"), "val": [], "train": blocks(args.new, "new_train")})
    # Frames of the final check must not resemble anything the old detector was trained on.
    check, a = drop_similar(fresh["test_wog"], files["train"] + held)
    extra, b = drop_similar([] if args.old_only else fresh["train"], held + check)
    if not args.old_only and not extra:
        raise SystemExit("Нет новых фото. Сначала запусти training.detector_new.")
    train = files["train"] + extra
    count = {k: sum(len(keep) for _, keep in v) for k, v in
             (("train", files["train"]), ("new_train", extra), ("val", files["val"]), ("new_val", check))}
    parent = (PARENT / "state.pt").read_bytes()
    digest = hashlib.sha256(parent + json.dumps(
        [[p.name, p.stat().st_size, keep] for p, keep in train] + [args.epochs, args.steps, LR, SEED]).encode()).hexdigest()
    log(time.strftime("\n%Y-%m-%d %H:%M"), "кадры", count, f"убрано похожих {a} и {b}")
    model = Joint()
    model.load_state_dict(torch.load(PARENT / "state.pt", map_location="cpu", weights_only=True)["selection"][3])
    infer = Inference(model)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=.01)
    checkpoint = folder / "state.pt"
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["digest"] != digest:
            raise SystemExit(f"Настройки или данные изменились. Переименуй папку {folder} и запусти снова.")
        model.load_state_dict(state["current"])
        opt.load_state_dict(state["opt"])
        first, high, best_epoch, best = (state[k] for k in ("epoch", "high", "best_epoch", "best"))
        log(f"Продолжаю после эпохи {first}/{args.epochs}")
    else:
        infer.eval()
        start = evaluate(lambda x: infer(x).numpy(), files["val"])
        first, high, best_epoch, best = 0, start["f1"], 0, copy.deepcopy(model.state_dict())
        log(f"до обучения: найдено {start['matches']}/{start['labels']}, лишних {start['predictions'] - start['matches']}, "
            f"F1 {start['f1']:.4f}")

    def pick(rng):
        """Batches of one epoch: a third from the new frames."""
        new = min(len(extra), args.steps // 3)
        old = min(len(files["train"]), args.steps - new)
        return [files["train"][k] for k in rng.choice(len(files["train"]), old, replace=False)] + [
            extra[k] for k in rng.choice(len(extra), new, replace=False)]

    steps = len(pick(np.random.default_rng(0)))
    for epoch in range(first, args.epochs):
        begin = time.monotonic()
        torch.manual_seed(SEED + epoch)
        rng = np.random.default_rng(SEED + epoch)
        model.train()
        for step, (x, labels) in enumerate(batches(pick(rng), rng)):
            done = (epoch * steps + step) / (args.epochs * steps)
            for group in opt.param_groups:
                group["lr"] = LR * min(1, (epoch * steps + step + 1) / 100) * (.05 + .95 * .5 * (1 + math.cos(math.pi * done)))
            x, labels = augment(x, labels, rng)
            loss = objective(model(low_light(x)), labels)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            opt.step()
            if step % 10 == 9:
                spent = (time.monotonic() - begin) / 60
                print(f"\rэпоха {epoch + 1}/{args.epochs}: {100 * (step + 1) // steps}%, "
                      f"до конца эпохи ~{spent * (steps - step - 1) / (step + 1):.0f} мин   ", end="", flush=True)
        infer.eval()
        score = evaluate(lambda x: infer(x).numpy(), files["val"])
        if score["f1"] > high:
            high, best_epoch, best = score["f1"], epoch + 1, copy.deepcopy(model.state_dict())
        tmp = folder / "new.pt"
        torch.save({"current": model.state_dict(), "opt": opt.state_dict(), "epoch": epoch + 1, "high": high,
                    "best_epoch": best_epoch, "best": best, "digest": digest}, tmp)
        tmp.replace(checkpoint)
        minutes = (time.monotonic() - begin) / 60
        print("\r", end="")
        log(f"эпоха {epoch + 1}/{args.epochs}: найдено {score['matches']}/{score['labels']}, "
            f"лишних {score['predictions'] - score['matches']}, F1 {score['f1']:.4f}; лучшая {best_epoch}; "
            f"{minutes:.1f} мин, осталось ~{minutes * (args.epochs - epoch - 1):.0f} мин")
    model.load_state_dict(best)
    credit = CREDIT if args.old_only else CREDIT + " AUTO.RIA Numberplate Dataset 2026-06-04, license not stated: " + URL
    run = export(model, folder, files["val"], {"dataset": credit, "best_epoch": best_epoch, "frames": count,
                                               "parent_sha256": hashlib.sha256(parent).hexdigest(), "cache_sha256": digest})
    report = {name: {who: evaluate(net, part) for who, net in (("old", session(PARENT / "detector.onnx")), ("new", run))}
              for name, part in (("val", files["val"]), ("new_val", check)) if part}
    (folder / "result.json").write_text(json.dumps(report, indent=2), "utf8")
    for name, pair in report.items():
        for who, r in pair.items():
            log(f"{name} {who}: найдено {r['matches']}/{r['labels']}, лишних {r['predictions'] - r['matches']}, F1 {r['f1']:.4f}")
    log("ГОТОВО. Результаты в", journal)


if __name__ == "__main__":
    main()
