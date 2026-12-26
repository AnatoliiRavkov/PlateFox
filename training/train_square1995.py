"""Tune the UA-1995 reader for two-row plates laid out as one row (a few minutes on a CPU).

Data: training.square1995_data, archive splits. Plates that occur in val or test are not trained on.
One-row crops of the UA-1995 training set are mixed in, so letters rare on two-row plates stay known.

python -m training.train_square1995 [--epochs 24] [--minutes 8]
"""
import argparse
import copy
import hashlib
import json
import re
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from platefox.square import CAR, SIZE, TRACTOR, normalize, relay
from training.train_cnn import Context, Reader
from training.train_sequence import ABC

FOLDER = Path("D:/platefox-square1995")
OUT = Path("local/square1995-v3")
COPIES = 4


def model():
    net = Reader()
    net.features.append(Context())
    net.head[0].padding = (0, 0)
    net.mask = net.mask[[2, 2, 2, 2, 2, 0, 0]]
    return net


def targets(texts):
    return torch.tensor([[ABC.index(c) for c in t] for t in texts])


def warp(gray, rng):
    """Random corner errors, blur, light and noise, before the two rows are laid out."""
    w, h = SIZE
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    shift = rng.normal(0, 1, (4, 2)) * [.022 * w, .028 * h] + rng.normal(0, 1, 2) * [.015 * w, .02 * h]
    out = cv2.warpPerspective(gray, cv2.getPerspectiveTransform(src, np.float32(src + shift)), SIZE,
                              borderMode=cv2.BORDER_REPLICATE)
    if rng.random() < .45:
        width = int(rng.uniform(42, 130))
        small = cv2.resize(out, (width, max(20, width * 2 // 3)), interpolation=cv2.INTER_AREA)
        out = cv2.resize(small, SIZE, interpolation=cv2.INTER_LINEAR)
    if rng.random() < .3:
        out = cv2.GaussianBlur(out, (0, 0), rng.uniform(.6, 2.4))
    if rng.random() < .35:
        ramp = np.linspace(rng.uniform(.55, 1), rng.uniform(.55, 1), w, dtype=np.float32)
        out = np.clip(out * ramp, 0, 255).astype(np.uint8)
    noise = rng.normal(0, rng.uniform(0, 7), out.shape)
    return np.clip(out + noise, 0, 255).astype(np.uint8)


def load(row, folder):
    name = re.sub(r'[<>:"/\\|?*]', "_", row["name"]) + Path(row["file"]).suffix
    gray = cv2.imdecode(np.fromfile(folder / row["split"] / name, np.uint8), cv2.IMREAD_GRAYSCALE)
    return cv2.resize(gray, SIZE, interpolation=cv2.INTER_AREA)


def tractors():
    """Ukrainian tractor plates by split; texts of val, test and of the whole-photo check are not trained on."""
    rows = [r for r in json.loads((FOLDER / "tractor.json").read_text("utf8")) if r["region"] == 12]
    blocked = {r["text"] for r in rows if r["split"] != "train"}
    blocked |= {i[1] for i in json.loads((FOLDER / "photos" / "info.json").read_text()) if not i[4]}
    out = {}
    for split in ("train", "val", "test"):
        kept, seen = [], set()
        for r in rows:
            if r["split"] == split and not (split == "train" and r["text"] in blocked):
                if split != "train" and r["text"] in seen:
                    continue
                seen.add(r["text"])
                kept.append(r)
        out[split] = np.stack([load(r, FOLDER / "tractor") for r in kept]), [r["text"] for r in kept]
    return out


def foreign(split):
    """Two-row plates that are not Ukrainian 1995 ones, up to 100 per class, with their class."""
    taken, images, kinds = Counter(), [], []
    for r in sorted(json.loads((FOLDER / "others.json").read_text("utf8")), key=lambda r: r["crc"]):
        taken[r["split"], r["region"]] += 1
        ours = r["region"] == 12 and re.fullmatch(r"[0-9]{5}[A-Z]{2}", r["text"])
        if r["split"] == split and taken[split, r["region"]] <= 100 and not ours:
            images.append(load(r, FOLDER / "others"))
            kinds.append(r["region"])
    return images, kinds

def even(net):
    """Targets that say nothing: equal shares of the symbols allowed in each slot."""
    allowed = (net.mask == 0).float()
    return allowed / allowed.sum(1, keepdim=True)


@torch.no_grad()
def exact(net, x, y):
    net.eval()
    p = torch.cat([net(b).softmax(-1) for b in x.split(256)])
    hit = (p.argmax(-1) == y).all(1)
    return int(hit.sum()), float(torch.log(p.gather(2, y[..., None]) + 1e-6).mean())


def one_row():
    """Real one-row training crops, already 24x128, kept from the UA-1995 training."""
    cache = FOLDER / "one-row.npz"
    if not cache.exists():
        from training.train_ua1995 import prepare

        _, (x, y) = prepare(False)
        np.savez_compressed(cache, x=x, y=y)
    with np.load(cache) as d:
        return torch.from_numpy(d["x"]), torch.from_numpy(d["y"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--minutes", type=float, default=8)
    args = parser.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.manual_seed(1995)
    rng = np.random.default_rng(1995)
    data = np.load(FOLDER / "gray.npz")
    field = tractors()
    print("tractor plates", {k: len(v[1]) for k, v in field.items()}, flush=True)
    texts = [*data["train_y"].tolist(), *field["train"][1]]
    tx, ty = np.concatenate([data["train_x"], field["train"][0]]), targets(texts)
    cars = len(data["train_y"])
    counts = {}
    for t in texts:
        counts[t] = counts.get(t, 0) + 1
    weight = np.array([1 / counts[t] for t in texts])
    vx = torch.from_numpy(np.stack([relay(normalize(g)) for g in data["val_x"]] + [
        relay(normalize(g, TRACTOR), layout=TRACTOR) for g in field["val"][0]]))
    vy = targets([*data["val_y"].tolist(), *field["val"][1]])
    ox, oy = one_row()
    held, held_y = ox[:1000].float() / 255, oy[:1000]
    ox, oy = ox[1000:], oy[1000:]
    net = model()
    source = Path("local/ua1995/full/resume.pt")
    state = torch.load(source, map_location="cpu", weights_only=True)
    net.load_state_dict(state["best"])
    best, high = copy.deepcopy(net.state_dict()), exact(net, vx, vy)
    print("before: two-row val", high, "one-row", exact(net, held, held_y)[0], "of 1000", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=4e-4, weight_decay=1e-3)
    steps = args.epochs * (len(tx) * COPIES * 6 // 5 // 96)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=1e-5)
    began = time.monotonic()
    strange, flat = foreign("val")[0], even(net)
    full = nn.functional.one_hot(ty, len(ABC)).float()
    ofull = nn.functional.one_hot(oy, len(ABC)).float()
    for epoch in range(1, args.epochs + 1):
        chosen = rng.choice(len(tx), len(tx) * COPIES, p=weight / weight.sum())
        rows, goals = [], []
        for i in chosen:
            kind, wrong = i >= cars, rng.random() < .12
            plate = warp(tx[i], rng)
            layout = TRACTOR if kind != wrong else CAR
            rows.append(relay(normalize(plate, layout), layout=layout))
            goal = full[i].clone()
            if wrong:  # the letter box of the other layout cuts the letters
                goal[5:] = flat[5:]
            goals.append(goal)
        for i in rng.choice(len(strange), len(chosen) // 5):
            layout = TRACTOR if rng.random() < .5 else CAR
            rows.append(relay(normalize(warp(strange[i], rng), layout), layout=layout))
            goals.append(flat)
        mix = rng.permutation(len(rows))
        x, y = torch.from_numpy(np.stack(rows))[mix], torch.stack(goals)[mix]
        net.train()
        for k in range(0, len(x) - 95, 96):
            extra = torch.randint(len(ox), (32,))
            batch = torch.cat([x[k:k + 96], ox[extra].float() / 255])
            goal = torch.cat([y[k:k + 96], ofull[extra]])
            loss = nn.functional.cross_entropy(net(batch).flatten(0, 1), goal.flatten(0, 1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2)
            opt.step()
            schedule.step()
        now = exact(net, vx, vy)
        if now > high:
            best, high = copy.deepcopy(net.state_dict()), now
        spent = (time.monotonic() - began) / 60
        print(f"epoch {epoch}/{args.epochs} loss {loss.item():.3f} val {now[0]}/{len(vy)} {now[1]:.3f} "
              f"best {high[0]} one-row {exact(net, held, held_y)[0]} {spent:.1f} min", flush=True)
        if spent > args.minutes:
            print("Stopped by time")
            break
    net.load_state_dict(best)
    export(net, vx, {"validation": {"exact": high[0], "count": len(vy)}, "train_count": len(tx),
                     "parent_sha256": hashlib.sha256(source.read_bytes()).hexdigest()})


def export(net, x, meta):
    import onnxruntime as ort

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "square1995.onnx"
    module = nn.Sequential(net.eval(), nn.Softmax(dim=-1)).eval()
    torch.onnx.export(module, x[:3], path, input_names=["image"], output_names=["prob"], opset_version=17,
                      dynamo=False, dynamic_axes={"image": {0: "N"}, "prob": {0: "N"}})
    got = ort.InferenceSession(path.read_bytes(), providers=["CPUExecutionProvider"]).run(None, {"image": x.numpy()})[0]
    np.testing.assert_allclose(got, module(x).detach().numpy(), atol=1e-4)
    parent = json.loads(Path("local/ua1995/full/ocr-vote.json").read_text("utf8"))
    keep = {k: parent[k] for k in ("schema", "version", "decoder", "slots", "alphabet", "layout", "size", "color",
                                   "scale", "input", "outputs", "format") if k in parent}
    cfg = {**keep, "source": "training/train_square1995.py", "license": "Local experiment; review before distribution",
           "file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "preprocessing": "square_1995",
           "dataset": "AUTO.RIA Numberplate Options Dataset 2024-05-11 and Numberplate OCR UA-1995 Dataset 2023-02-06, "
                      "Copyright 2018-2024 ARS Online OU. CC BY 4.0 https://creativecommons.org/licenses/by/4.0/ . "
                      "Two-row crops were laid out as one row, distorted and used for fine tuning; "
                      "two-row plates of other types served as examples without an answer.", **meta}
    (OUT / "square1995.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False), "utf8")
    print("Exported", path, path.stat().st_size)


if __name__ == "__main__":
    main()
