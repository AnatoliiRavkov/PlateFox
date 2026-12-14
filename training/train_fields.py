"""Train a compact whole-field reader from an existing one-line v4 checkpoint."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from platevision.fields import fields
from training.compact_data import ROOT, select
from training.corner_data import PIN, URL
from training.train_cnn import ABC, Context, Reader, save_model
from training.train_compact import detector_jitter


def prepare(robust=False):
    items, labels, _ = select()
    seen = set()
    for split in ("val", "test_wog"):
        paths = list(Path("local/detection-v2").glob(split + "-*.npz"))
        if not paths:
            raise FileNotFoundError(split)
        for path in paths:
            with np.load(path) as data:
                seen.update(data["hashes"].tolist())
    xx, yy = [], []
    for item in items:
        with np.load(ROOT / f"{item.CRC}-{item.file_size}.npz") as data:
            sha = str(data["digest"])
            if sha in seen:
                continue
            seen.add(sha)
            for j, label in enumerate(labels[Path(item.filename).name]):
                image = data[str(j)]
                variants = [image] + [
                    detector_jitter(image, int(sha[:16], 16) + j + 83 + k)
                    for k in range(3)
                ]
                if robust:
                    import cv2

                    rng = np.random.default_rng(int(sha[16:32], 16) + j)
                    for variant in variants[1:4]:
                        matrix = cv2.getRotationMatrix2D(
                            (120, 80), rng.uniform(-6, 6), rng.uniform(0.93, 1.07)
                        )
                        shear = rng.uniform(-0.24, 0.24)
                        matrix[0, 1] += shear
                        matrix[0, 2] -= shear * 80
                        warped = cv2.warpAffine(
                            variant, matrix, (240, 160), borderMode=cv2.BORDER_REPLICATE
                        )
                        if rng.random() < 0.5:
                            warped = cv2.GaussianBlur(
                                warped, (7, 7), rng.uniform(0.7, 2.2)
                            )
                        variants.append(warped)
                xx.append([[*fields(im)] for im in variants])
                yy.append([ABC.index(c) for c in label])
    return torch.from_numpy(np.asarray(xx)), torch.tensor(yy)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--robust", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(83)
    torch.set_num_threads(2)
    parent = Path("local/cnn-v4/state.pt")
    net = Reader()
    net.features.append(Context())
    net.load_state_dict(
        torch.load(parent, map_location="cpu", weights_only=True)["best"]
    )
    net.eval()
    x, y = prepare(args.robust)
    digest = hashlib.sha256(x.numpy().tobytes() + y.numpy().tobytes()).hexdigest()
    opt = torch.optim.AdamW(net.parameters(), lr=0.00035)
    epochs = 12 if args.robust else 10
    for epoch in range(epochs):
        total = 0
        for ids in torch.randperm(len(x)).split(40):
            batch = x[ids, torch.randint(0, x.shape[1], (len(ids),)) if epoch else 0]
            logits = net(batch.flatten(0, 1)).reshape(len(ids), 2, 8, -1)
            loss = (
                F.cross_entropy(
                    logits.flatten(0, 2),
                    y[ids].repeat_interleave(2, 0).flatten(),
                    reduction="none",
                )
                .reshape(-1, 2, 8)
                .mean(-1)
            )
            best = loss.min(1).values.mean()
            opt.zero_grad(set_to_none=True)
            best.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 2.0, error_if_nonfinite=True
            )
            opt.step()
            total += best.item() * len(ids)
        if epoch in (0, 4, 9):
            print(epoch + 1, len(x), total / len(x), flush=True)
    folder = ROOT / ("fields-v2" if args.robust else "fields")
    folder.mkdir(exist_ok=True)
    save_model(
        net,
        folder,
        ((x[:, 0, 0] * 255).byte(), y),
        {
            "source": "training/train_fields.py",
            "dataset": URL,
            "archive_index_sha256": PIN,
            "seed": 83,
            "epochs": epochs,
            "parent_sha256": hashlib.sha256(parent.read_bytes()).hexdigest(),
            "train_count": len(x),
            "cache_sha256": digest,
            "split": "train only, exclude val and test_wog labels and image hashes",
            "augmentation": "original and three seeded corner perturbations",
            "extra_slant_rotation_blur": args.robust,
            "preprocessing": "compact_fields",
            "decoder": "ua_fields",
        },
    )


if __name__ == "__main__":
    main()
