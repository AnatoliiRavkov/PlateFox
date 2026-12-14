"""Train the seven-position Ukrainian 1995 reader on disjoint AUTO.RIA crops."""

import copy
import hashlib
import io
import json
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from benchmarks.ua1995 import PIN, ROOT, SIZE, START, URL, block, bounds, groups, unpack
from benchmarks.ua_originals import canonical


def selection(split, full):
    items = list(groups(split, 256 if split != "test" else 64))
    ann = [g for g in items if "/ann/" in g[0].filename]
    imgs = [g for g in items if "/img/" in g[0].filename]
    if split == "train" and not full:
        imgs = imgs[::6]
    return ann, imgs


def fetch(full=False):
    with ThreadPoolExecutor(6) as pool:
        for split in ("val", "train", "test"):
            ann, imgs = selection(split, full)
            for n, _ in enumerate(
                pool.map(lambda g: len(block(*bounds(g))), ann + imgs), 1
            ):
                if n % 20 == 0:
                    print(f"Download/cache {split} {n}/{len(ann) + len(imgs)}")
            print("Cached", split, flush=True)


def prepare(full):
    import re

    from PIL import Image

    from platefox.standard import sequence_tensor
    from training.train_sequence import ABC

    blocked = set()
    hashes = set()
    datasets = []
    with zipfile.ZipFile(io.BytesIO(block(START, SIZE))) as z:
        for split in ("test", "val", "train"):
            ann, imgs = selection(split, full)
            labels = {
                key: canonical(json.loads(raw)["description"].strip())
                for g in ann
                for key, raw in unpack(z, g)
            }
            x, y = [], []
            current = set()
            for n, group in enumerate(imgs, 1):
                if n % 10 == 0:
                    print(f"Preparing {split} {n}/{len(imgs)}")
                for key, raw in unpack(z, group):
                    label = labels[key]
                    sha = hashlib.sha256(raw).digest()
                    duplicate = sha in hashes
                    hashes.add(sha)
                    if (
                        split == "test"
                        or label in blocked
                        or duplicate
                        or not re.fullmatch("[0-9]{5}[ABCEHIKMOPTX]{2}", label)
                    ):
                        continue
                    if split == "val" and label in current:
                        continue
                    with Image.open(io.BytesIO(raw)) as image:
                        tensor = sequence_tensor(image.convert("RGB"))
                    if tensor is not None:
                        x.append(np.rint(tensor * 255).astype(np.uint8))
                        y.append([ABC.index(c) for c in label])
                        current.add(label)
            blocked.update(labels.values())
            if split != "test":
                print(split, len(x), len(current), flush=True)
                datasets.append((np.stack(x), np.array(y, dtype=np.int64)))
    return datasets


def train(full, epochs):
    import torch

    from training.train_cnn import Context, Reader

    torch.manual_seed(1995)
    torch.set_num_threads(4)
    folder = ROOT / ("full" if full else "pilot")
    folder.mkdir(exist_ok=True)
    (vx, vy), (tx, ty) = [
        tuple(torch.from_numpy(a) for a in data) for data in prepare(full)
    ]
    model = Reader()
    model.features.append(Context())
    model.load_state_dict(
        torch.load("local/cnn-v4/state.pt", map_location="cpu", weights_only=True)[
            "best"
        ]
    )
    model.head[0].padding = (0, 0)
    model.mask = model.mask[[2, 2, 2, 2, 2, 0, 0]]
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    checkpoint = folder / "resume.pt"
    digest = hashlib.sha256()
    for tensor in (vx, vy, tx, ty):
        digest.update(tensor.numpy())
    signature = (PIN, digest.hexdigest(), epochs, full)
    start = 0
    best = -1
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["signature"] != signature:
            raise ValueError(
                "Data or epoch count changed. Preserve resume.pt and restore original settings."
            )
        model.load_state_dict(state["current"])
        opt.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        best = state["score"]
        best_weights = state["best"]
        start = state["epoch"]
        torch.set_rng_state(state["rng"])
        print(f"Restored {start}/{epochs} epochs")
    for epoch in range(start, epochs):
        model.train()
        batches = torch.randperm(len(tx)).split(96)
        for step, batch in enumerate(batches, 1):
            if step % 50 == 0:
                print(f"Epoch {epoch + 1}/{epochs}, batch {step}/{len(batches)}")
            x = tx[batch].float() / 255
            opt.zero_grad()
            pred = model(x)
            loss = torch.nn.functional.cross_entropy(pred.transpose(1, 2), ty[batch])
            loss.backward()
            opt.step()
        scheduler.step()
        model.eval()
        with torch.no_grad():
            matches = (
                torch.cat([model(x.float() / 255).argmax(-1) for x in vx.split(128)])
                == vy
            )
            exact = int(matches.all(1).sum())
        if exact > best:
            best = exact
            best_weights = copy.deepcopy(model.state_dict())
        state = {
            "signature": signature,
            "current": model.state_dict(),
            "optimizer": opt.state_dict(),
            "scheduler": scheduler.state_dict(),
            "score": best,
            "best": best_weights,
            "epoch": epoch + 1,
            "rng": torch.get_rng_state(),
        }
        temp = folder / "resume.tmp"
        torch.save(state, temp)
        temp.replace(checkpoint)
        print(
            f"Saved epoch {epoch + 1}/{epochs}, validation {exact}/{len(vx)} ({exact / len(vx):.2%}), best {best / len(vx):.2%}"
        )
    model.load_state_dict(best_weights)
    torch.save(best_weights, folder / "best.tmp")
    (folder / "best.tmp").replace(folder / "best.pt")
    export(model, folder, vx, len(tx), len(vx), best, epochs, full)


def export(model, folder, example, train_count, val_count, best, epochs, full):
    """Check batch parity and write the seven-slot manifest."""
    from training.train_cnn import CREDIT, save_model

    save_model(
        model,
        folder,
        (example, None),
        {
            "source": "training/train_ua1995.py",
            "slots": "DDDDDLL",
            "dataset": CREDIT
            + " Transfer to AUTO.RIA UA-1995, ARS Online OU 2018-2023, CC BY 4.0, "
            + URL,
            "train_count": train_count,
            "val_count": val_count,
            "val_exact": best,
            "epochs": epochs,
            "full": full,
            "archive_index_sha256": PIN,
        },
    )

    if full:
        cfg = json.loads((folder / "ocr.json").read_text(encoding="utf8"))
        cfg.update(refine_rows=True, early_exit=0.99, retry_original=True)
        (folder / "ocr-refined.json").write_text(
            json.dumps(cfg, indent=2), encoding="utf8"
        )

        cfg["trim_vertical"] = True
        (folder / "ocr-trimmed.json").write_text(
            json.dumps(cfg, indent=2), encoding="utf8"
        )

        cfg["glyph_vote"] = True
        (folder / "ocr-vote.json").write_text(
            json.dumps(cfg, indent=2), encoding="utf8"
        )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("epochs must be positive")
    fetch(args.full)
    train(args.full, args.epochs)
