"""Train a shared compact-plate glyph classifier on AUTO.RIA train frames."""

import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn
from torch.nn import functional as F

from platevision.compact_glyphs import glyph_rows
from training.compact_data import ROOT, select
from training.corner_data import PIN, URL
from training.train_cnn import ABC
from training.train_compact import detector_jitter


def prepare():
    items, labels, _ = select()
    seen = set()
    for split in ("val", "test_wog"):
        paths = list(Path("local/detection-v2").glob(split + "-*.npz"))
        if not paths:
            raise FileNotFoundError(split)
        for path in paths:
            with np.load(path) as data:
                seen.update(data["hashes"].tolist())
    x, y = [], []
    for item in items:
        with np.load(ROOT / f"{item.CRC}-{item.file_size}.npz") as data:
            sha = str(data["digest"])
            if sha in seen:
                continue
            seen.add(sha)
            for j, label in enumerate(labels[Path(item.filename).name]):
                im = data[str(j)]
                for variant in (im, detector_jitter(im, int(sha[:16], 16) + j + 83)):
                    options = list(glyph_rows(variant))
                    if not options:
                        continue
                    cost, rows = min(options, key=lambda z: z[0])
                    if cost > 5:
                        continue
                    x.extend(rows)
                    y.extend(ABC.index(c) for c in label)
    return torch.from_numpy(np.stack(x)), torch.tensor(y)


def main():
    torch.manual_seed(925)
    torch.set_num_threads(2)
    x, y = prepare()
    print("train glyphs", len(x), torch.bincount(y).tolist(), flush=True)
    model = nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1),
        nn.BatchNorm2d(16),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1),
        nn.BatchNorm2d(32),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(32, 48, 3, padding=1),
        nn.BatchNorm2d(48),
        nn.ReLU(),
        nn.Flatten(),
        nn.Dropout(0.2),
        nn.Linear(48 * 6 * 5, len(ABC)),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    for epoch in range(10):
        if epoch == 7:
            opt.param_groups[0]["lr"] = 0.0005
        for ids in torch.randperm(len(x)).split(128):
            b = x[ids]
            theta = torch.eye(2, 3).expand(len(b), 2, 3) + torch.randn(
                len(b), 2, 3
            ) * torch.tensor([[0.1, 0.13, 0.06], [0.06, 0.06, 0.05]])
            b = F.grid_sample(
                b,
                F.affine_grid(theta, b.shape, align_corners=False),
                align_corners=False,
            )
            if torch.rand(()) < 0.4:
                b = F.avg_pool2d(b, 3, 1, 1)
            b = (b + torch.randn_like(b) * 0.045).clamp(0, 1)
            logits = model(b)
            logits = logits.masked_fill(
                (y[ids, None] < 12) != (torch.arange(len(ABC)) < 12), -100
            )
            loss = F.cross_entropy(logits, y[ids], reduction="none")
            loss = loss.clamp(max=4).mean() if epoch >= 2 else loss.mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if epoch in (0, 4, 9):
            print(epoch + 1, loss.item(), flush=True)
    folder = ROOT / "glyphs"
    folder.mkdir(exist_ok=True)
    path = folder / "candidate.onnx"
    model.eval()
    torch.onnx.export(
        model,
        x[:8],
        path,
        input_names=["glyph"],
        output_names=["logits"],
        dynamic_axes={"glyph": {0: "N"}, "logits": {0: "N"}},
        opset_version=17,
        dynamo=False,
    )
    onnx.checker.check_model(str(path))
    session = ort.InferenceSession(
        path.read_bytes(), providers=["CPUExecutionProvider"]
    )
    for n in [1, 8]:
        np.testing.assert_allclose(
            session.run(None, {"glyph": x[:n].numpy()})[0],
            model(x[:n]).detach().numpy(),
            atol=1e-4,
        )
    path = path.replace(folder / "glyphs.onnx")
    cfg = {
        "schema": 1,
        "version": "1",
        "source": "training/train_compact_glyphs.py",
        "dataset": URL,
        "archive_index_sha256": PIN,
        "file": path.name,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "license": "Local experiment; review before distribution",
        "split": "train only, excluding val and test_wog texts and frame hashes",
        "cache_sha256": hashlib.sha256(
            x.numpy().tobytes() + y.numpy().tobytes()
        ).hexdigest(),
        "train_count": len(x),
        "seed": 925,
        "epochs": 10,
        "alphabet": ABC,
        "decoder": "compact_glyphs",
        "layout": "NCHW",
        "color": "GRAY",
        "size": [20, 24],
        "scale": 1 / 255,
        "preprocessing": "compact_glyphs",
        "format": "logits",
        "input": "glyph",
        "outputs": ["logits"],
    }
    (folder / "glyphs.json").write_text(json.dumps(cfg, indent=2))


if __name__ == "__main__":
    main()
