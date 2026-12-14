"""Ukrainian sequence reader with a transferred CNN, global attention and CTC."""

import argparse
import copy
import hashlib
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from training.train_cnn import ABC, Context, Reader, load, save_model

BLANK = len(ABC)
PARENT = Path("local/cnn-v4/state.pt")


class SequenceReader(nn.Module):
    """Slide the v4 projection at stride one and mix context across 16 steps."""

    def __init__(self, parent):
        super().__init__()
        self.features = parent.features
        self.project = parent.head[0]
        self.project.stride = (1, 1)
        self.norm = nn.LayerNorm(96)
        self.qkv = nn.Linear(96, 96 * 3)
        self.out = nn.Linear(96, 96)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.classifier = nn.Linear(96, BLANK + 1)
        with torch.no_grad():
            self.classifier.weight[:-1].copy_(parent.head[-1].weight[:, :, 0, 0])
            self.classifier.bias[:-1].copy_(parent.head[-1].bias)
            self.classifier.weight[-1].zero_()
            self.classifier.bias[-1].zero_()
        # Alternating initialization provides a separator for repeated glyphs.
        bias = torch.zeros(16, BLANK + 1)
        bias[1::2, -1] = 12
        self.position = nn.Parameter(bias)

    def forward(self, image):
        features = F.pad(self.features(image), (0, 1))
        seq = F.relu(self.project(features)).squeeze(2).transpose(1, 2)
        q, k, v = (
            self.qkv(self.norm(seq))
            .reshape(-1, 16, 3, 4, 24)
            .permute(2, 0, 3, 1, 4)
            .unbind()
        )
        weights = (q @ k.transpose(-1, -2) / 24**0.5).softmax(-1)
        context = (weights @ v).transpose(1, 2).reshape(-1, 16, 96)
        return self.classifier(seq + self.out(context)) + self.position


def augment(x, y):
    """Mask complete outer glyphs to train shorter sequences, including repeats."""
    n = len(x)
    trim = torch.randint(0, 3, (n,)) * (torch.rand(n) < 0.25)
    left = torch.randint(0, 2, (n,)) * trim
    right = trim - left
    cols = torch.arange(128)[None, :]
    pixels = (cols >= 16 * left[:, None]) & (cols < 128 - 16 * right[:, None])
    slots = torch.arange(8)[None, :]
    chars = (slots >= left[:, None]) & (slots < 8 - right[:, None])
    return x * pixels[:, None, None, :], y[chars], 8 - trim


@torch.no_grad()
def evaluate(net, data):
    net.eval()
    x, y = data
    count = 0
    for batch, truth in zip(x.split(64), y.split(64), strict=True):
        for pred, target in zip(
            net(batch.float() / 255).argmax(-1), truth, strict=True
        ):
            tokens = torch.unique_consecutive(pred)
            count += int(torch.equal(tokens[tokens != BLANK], target))
    return count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(774)
    folder = Path("local/ctc-full" if args.full else "local/ctc-pilot")
    folder.mkdir(exist_ok=True)
    splits, digest = load(False)
    x, y = splits["train"]
    if not args.full:
        idx = torch.randperm(len(x))[:3072]
        x, y = x[idx], y[idx]
    parent = Reader()
    parent.features.append(Context())
    parent.load_state_dict(
        torch.load(PARENT, map_location="cpu", weights_only=True)["best"]
    )
    net = SequenceReader(parent)
    opt = torch.optim.AdamW(
        [
            {"params": net.features.parameters(), "lr": 0.00004},
            {
                "params": [
                    p
                    for name, p in net.named_parameters()
                    if not name.startswith("features.")
                ],
                "lr": 0.0006,
            },
        ]
    )
    epochs = 12 if args.full else 3
    best = -1
    start = 0
    path = folder / "state.pt"
    if path.exists():
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["digest"] != digest:
            raise ValueError("Training cache changed")
        net.load_state_dict(state["net"])
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        start, best, weights = state["epoch"], state["score"], state["best"]
    for epoch in range(start, epochs):
        net.train()
        net.features.eval()
        for ids in torch.randperm(len(x)).split(64):
            batch, targets, lengths = augment(x[ids].float() / 255, y[ids])
            logits = net(batch).log_softmax(-1).transpose(0, 1)
            loss = F.ctc_loss(
                logits, targets, torch.full_like(lengths, 16), lengths, blank=BLANK
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.0, error_if_nonfinite=True)
            opt.step()
        score = evaluate(net, splits["val"])
        print(epoch + 1, "validation exact", score, len(splits["val"][0]), flush=True)
        if score > best:
            best, weights = score, copy.deepcopy(net.state_dict())
        tmp = folder / "pending.pt"
        torch.save(
            {
                "epoch": epoch + 1,
                "net": net.state_dict(),
                "optimizer": opt.state_dict(),
                "rng": torch.get_rng_state(),
                "best": weights,
                "score": best,
                "digest": digest,
            },
            tmp,
        )
        tmp.replace(path)
    net.load_state_dict(weights)
    save_model(
        net,
        folder,
        (x, y),
        {
            "source": "training/train_ctc.py",
            "decoder": "ctc",
            "views": 5,
            "slots": None,
            "pad": "_",
            "alphabet": ABC + "_",
            "seed": 774,
            "train_count": len(x),
            "epochs": epochs,
            "parent_sha256": hashlib.sha256(PARENT.read_bytes()).hexdigest(),
            "cache_sha256": digest,
            "pilot": not args.full,
            "augmentation": "masked outer characters",
            "validation_exact": best,
            "split": "AUTO.RIA OCR train only, selection on val",
        },
    )
    print("exported", folder, flush=True)


if __name__ == "__main__":
    main()
