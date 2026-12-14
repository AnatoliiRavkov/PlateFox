"""Fit a UA format selector with region-code priors on validation crops, then test once.

python -m benchmarks.ua_format_prior local/ua-routing-val.pkl local/ua-routing.pkl

Inputs are caches written by benchmarks.ua_routing (cache-val / cache). Priors are
code frequencies from train labels only (local/ua-format-priors.pkl): modern
plates carry the region in the first two letters, UA-1995 in the last two.
Weights are chosen on validation crops (even/odd cross-check), then applied
unchanged to the reused test caches.
"""

import pickle
import sys

import numpy as np


def logp(table, code):
    total = sum(table.values())
    return float(np.log((table.get(code, 0) + 0.5) / (total + 0.5 * 400)))


def features(rec, priors):
    m, l = rec["modern"], rec["legacy"]

    def mean(item):
        return float(np.log(np.maximum(item[1], 1e-12)).mean()) if item[1] else -30.0

    return [
        rec["ens_margin"],
        mean(m) - mean(l),
        logp(priors["modern_prefix"], m[0][:2]) if m[0] else -12.0,
        logp(priors["legacy_suffix"], l[0][5:]) if len(l[0]) == 7 else -12.0,
        float(rec.get("modern_final") is None) - float(rec.get("legacy_final") is None),
    ]


def fit(x, y, steps=4000, lr=0.1, l2=1e-3):
    mu, sd = x.mean(0), x.std(0) + 1e-9
    z = (x - mu) / sd
    w, b = np.zeros(z.shape[1]), 0.0
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(z @ w + b)))
        g = p - y
        w -= lr * (z.T @ g / len(y) + l2 * w)
        b -= lr * g.mean()
    return mu, sd, w, b


def decide(model, x):
    mu, sd, w, b = model
    return ((x - mu) / sd) @ w + b > 0  # True means modern


def score(records, picks):
    from benchmarks.ua_routing import route

    c = {"exact": 0, "wrong": 0, "tested": 0}
    for rec, pick in zip(records, picks, strict=True):
        c["tested"] += 1
        if not rec["row"]:
            continue
        key = route(rec, "current")[0] if pick is None else ("modern" if pick else "legacy")
        got = rec.get(key + "_final")
        c["exact"] += got == rec["label"]
        c["wrong"] += got is not None and got != rec["label"]
    return c


def run(records, priors, model=None):
    rows = [r for r in records if r["row"]]
    x = np.array([features(r, priors) for r in rows])
    if model is None:
        return x, rows
    picks = iter(decide(model, x))
    return [next(picks) if r["row"] else None for r in records]


def main():
    val_path, test_path = sys.argv[1:3]
    with open("local/ua-format-priors.pkl", "rb") as f:
        priors = pickle.load(f)
    with open(val_path, "rb") as f:
        val = pickle.load(f)
    x, rows = run(val, priors)
    y = np.array([r["kind"] == "modern" for r in rows], dtype=float)
    halves = [np.arange(len(rows)) % 2 == k for k in (0, 1)]
    for k, part in enumerate(halves):
        model = fit(x[part], y[part])
        held = [r for r, keep in zip(rows, ~part, strict=True) if keep]
        print(f"val fit on half {k}, held out:", "current", score(held, [None] * len(held)),
              "prior", score(held, list(decide(model, x[~part]))))
    model = fit(x, y)
    print("weights (ens_margin, mean diff, modern prefix, legacy suffix, rejected):",
          np.round(model[2], 3), round(model[3], 3))
    with open("local/ua-format-selector.pkl", "wb") as f:
        pickle.dump({"model": model, "priors": priors}, f)
    with open(test_path, "rb") as f:
        test = pickle.load(f)
    picks = run(test, priors, model)
    for kind in ("modern", "legacy"):
        idx = [i for i, r in enumerate(test) if r["kind"] == kind]
        part = [test[i] for i in idx]
        print("test", kind, "current", score(part, [None] * len(part)),
              "prior", score(part, [picks[i] for i in idx]))


if __name__ == "__main__":
    main()
