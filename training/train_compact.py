"""Short local fine-tune of v4 on compact layouts, never overwrite v4."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn

from platevision.stacked import compact_views
from training.compact_data import ROOT, select
from training.compact_light import adverse_crop
from training.corner_data import PIN, URL
from training.train_cnn import ABC, Context, Reader, save_model


def detector_jitter(image, seed):
    """Perturb corners before segmentation, retaining the original canvas."""
    import cv2

    rng = np.random.default_rng(seed)
    h, w = image.shape[:2]
    corners = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    shift = rng.uniform(-0.025, 0.025, (1, 2))
    offsets = (shift + rng.uniform(-0.045, 0.045, (4, 2))) * [w, h]
    transform = cv2.getPerspectiveTransform(
        corners, corners + offsets.astype(np.float32)
    )
    warped = cv2.warpPerspective(
        image, transform, (w, h), borderMode=cv2.BORDER_REPLICATE
    )
    if rng.random() < 0.5:
        scale = rng.uniform(0.35, 0.75)
        small = cv2.resize(
            warped, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
        )
        warped = cv2.resize(small, (w, h))
    return warped


def prepare(augment=False, adverse=False):
    items, labels, _ = select()
    seen = set()
    for split in ("val", "test_wog"):
        paths = list(Path("local/detection-v2").glob(split + "-*.npz"))
        if not paths:
            raise FileNotFoundError(split)
        for path in paths:
            with np.load(path) as data:
                seen.update(data["hashes"].tolist())
    rows, targets = [], []
    digest = hashlib.sha256()
    frames = 0
    for item in items:
        with np.load(ROOT / f"{item.CRC}-{item.file_size}.npz") as data:
            sha = str(data["digest"])
            if sha in seen:
                continue
            seen.add(sha)
            frames += 1
            for j, label in enumerate(labels[Path(item.filename).name]):
                image = data[str(j)]
                views = compact_views(Image.fromarray(image))
                if augment:
                    variant = detector_jitter(image, int(sha[:16], 16) + j + 83)
                    views.extend(compact_views(Image.fromarray(variant)))
                    if adverse:
                        dark = adverse_crop(variant, int(sha[16:32], 16) + j + 83)
                        views.extend(compact_views(Image.fromarray(dark)))
                for view in views:
                    digest.update((sha + label).encode() + view.tobytes())
                    rows.append(view)
                    targets.append([ABC.index(c) for c in label])
    return (
        torch.from_numpy(np.stack(rows)),
        torch.tensor(targets),
        digest.hexdigest(),
        frames,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--jitter", action="store_true", help="Train a separate compact v2 candidate"
    )
    parser.add_argument(
        "--adverse",
        action="store_true",
        help="Train v3 with jitter, low light and motion blur",
    )
    args = parser.parse_args()
    torch.manual_seed(83)
    torch.set_num_threads(2)
    folder = ROOT / ("v3" if args.adverse else "v2" if args.jitter else "experiment")
    folder.mkdir(exist_ok=True)
    parent = Path("local/cnn-v4/state.pt")
    model = Reader()
    model.features.append(Context())
    model.load_state_dict(
        torch.load(parent, map_location="cpu", weights_only=True)["best"]
    )
    model.eval()
    x, y, digest, frames = prepare(args.jitter or args.adverse, args.adverse)
    with torch.no_grad():
        hits = torch.cat([model(b).argmax(-1) for b in x.split(64)])
        keep = (hits == y).sum(1) >= 4
    x, y = x[keep], y[keep]
    print("frames, usable views", frames, len(x), flush=True)
    if len(x) < 100:
        raise ValueError("Insufficient readable training views")
    opt = torch.optim.AdamW(model.parameters(), lr=0.00008)
    for epoch in range(3):
        for idx in torch.randperm(len(x)).split(48):
            batch = x[idx]
            opt.zero_grad()
            logits = model((batch + torch.randn_like(batch) * 0.025).clamp(0, 1))
            loss = nn.functional.cross_entropy(logits.flatten(0, 1), y[idx].flatten())
            loss.backward()
            opt.step()
        print("epoch", epoch + 1, flush=True)
    meta = {
        "source": "training/train_compact.py",
        "dataset": URL,
        "archive_index_sha256": PIN,
        "parent_sha256": hashlib.sha256(parent.read_bytes()).hexdigest(),
        "cache_sha256": digest,
        "train_count": len(x),
        "detector_jitter": args.jitter or args.adverse,
        "augmentation": "one corner perturbation per crop, optional downscale"
        if args.jitter or args.adverse
        else "none",
        "training_script_sha256": hashlib.sha256(
            Path(__file__).read_bytes()
        ).hexdigest(),
        "train_frames": frames,
        "seed": 83,
        "epochs": 3,
        "views": 5,
        "perspective_retry": True,
        "split": "train, compact only, excludes val/test_wog texts and frame hashes",
        "parent_manifest": json.loads(
            Path("local/cnn-v4/ocr-perspective.json").read_text()
        )["sha256"],
    }
    if args.adverse:
        meta["augmentation"] += (
            ", additional low-light view with directional blur and sensor noise"
        )
        meta["light_script_sha256"] = hashlib.sha256(
            Path(__file__).with_name("compact_light.py").read_bytes()
        ).hexdigest()
    save_model(model, folder, ((x * 255).byte(), y), meta)


if __name__ == "__main__":
    main()
