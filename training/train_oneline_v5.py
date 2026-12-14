"""Short one-line v5 experiment using clean v4 predictions as soft targets."""

import copy
import hashlib
from pathlib import Path

import torch
from torch.nn import functional as F

from training.train_cnn import Context, Reader, load, save_model

SEED = 921
COUNT = 4096


def degrade(clean):
    """Simulate character resolution loss and horizontal smear at crop scale."""
    w = int(torch.randint(64, 106, ()).item())
    h = int(torch.randint(12, 22, ()).item())
    small = F.interpolate(clean, (h, w), mode="area")
    low = F.interpolate(small, (24, 128), mode="bilinear", align_corners=False)
    blurred = F.avg_pool2d(F.pad(low, (1, 1, 0, 0), mode="replicate"), (1, 3), 1)
    mix = torch.rand(len(clean), 1, 1, 1)
    return (torch.lerp(low, blurred, mix) + 0.018 * torch.randn_like(low)).clamp(0, 1)


def main():
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    folder = Path("local/cnn-v5")
    folder.mkdir(exist_ok=True)
    parent = Path("local/cnn-v4/state.pt")
    teacher = Reader()
    teacher.features.append(Context())
    teacher.load_state_dict(
        torch.load(parent, map_location="cpu", weights_only=True)["best"]
    )
    teacher.eval()
    student = copy.deepcopy(teacher)
    teacher.requires_grad_(False)
    # Keep batch statistics fixed to avoid adapting exclusively to blurred crops.
    student.eval()
    splits, digest = load(False)
    images, labels = splits["train"]
    if len(images) < COUNT:
        raise ValueError("Full AUTO.RIA train cache required")
    indices = torch.randperm(len(images))[:COUNT]
    x, y = images[indices], labels[indices]
    del splits, images, labels
    clean = x.float() / 255
    targets = torch.cat([(teacher(batch) / 2).softmax(-1) for batch in clean.split(64)])
    optimizer = torch.optim.AdamW(student.parameters(), lr=0.00004)
    for epoch in range(2):
        for ids in torch.randperm(COUNT).split(64):
            source = clean[ids]
            noisy = degrade(source)
            batch = torch.where(torch.rand(len(ids), 1, 1, 1) < 0.5, noisy, source)
            logits = student(batch)
            hard = F.cross_entropy(logits.flatten(0, 1), y[ids].flatten())
            soft = F.kl_div(
                (logits / 2).log_softmax(-1), targets[ids], reduction="none"
            )
            loss = 0.7 * hard + 0.3 * 4 * soft.sum(-1).mean()
            if not torch.isfinite(loss):
                raise ValueError("Non-finite loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                student.parameters(), 1.0, error_if_nonfinite=True
            )
            optimizer.step()
        print("epoch", epoch + 1, flush=True)
    meta = {
        "source": "training/train_oneline_v5.py",
        "parent_sha256": hashlib.sha256(parent.read_bytes()).hexdigest(),
        "training_script_sha256": hashlib.sha256(
            Path(__file__).read_bytes()
        ).hexdigest(),
        "cache_sha256": digest,
        "train_count": COUNT,
        "seed": SEED,
        "train_indices_sha256": hashlib.sha256(indices.numpy().tobytes()).hexdigest(),
        "split": "train only, no extra views",
        "epochs": 2,
        "augmentation": "50% chance of downsampling, horizontal blur and noise",
        "distillation": "v4 clean logits, T=2, weight 0.3",
        "views": 5,
        "perspective_retry": True,
    }
    save_model(student, folder, (x, y), meta)
    tmp = folder / "candidate.pt"
    torch.save({"best": student.state_dict(), "meta": meta}, tmp)
    tmp.replace(folder / "state.pt")


if __name__ == "__main__":
    main()
