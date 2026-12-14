"""Optional five-view inference for Ukrainian fixed-layout CNNs."""

from functools import lru_cache

import numpy as np


@lru_cache(maxsize=1)
def _maps():
    yy, xx = np.mgrid[-1:1:24j, -1:1:128j].astype(np.float32)
    return [
        ((1 + (xx + k) / (1 + k * xx)) * 63.5, (1 + yy / (1 + k * xx)) * 11.5)
        for k in (-0.08, 0.08, -0.16, 0.16, -0.24, 0.24)
    ]


def perspective(network, rows):
    """Retry uncertain rows with six projective warps and require a log-score gain."""
    import cv2

    for start in range(0, len(rows), 32):
        group = rows[start : start + 32]
        results = list(ensemble(network, group))

        def score(p):
            return np.log(p.max(-1) + 1e-10).mean(-1)

        indices = [i for i, (p,) in enumerate(results) if score(p) < -0.03]
        if indices:
            variants = [
                cv2.remap(
                    group[i][0], u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
                )[None]
                for i in indices
                for u, v in _maps()
            ]
            outputs = iter(network.run(variants))
            for i in indices:
                candidates = np.stack([next(outputs)[0] for _ in _maps()])
                best = candidates[score(candidates).argmax()]
                if score(best) > score(results[i][0]) + 0.03:
                    results[i] = [best]
        yield from results


def vote(primary, secondary, rows):
    """Run a second reader on weak rows and preserve the competing hypothesis."""
    for start in range(0, len(rows), 32):
        group = rows[start : start + 32]
        results = [(p, None) for (p,) in perspective(primary, group)]
        weak = [i for i, (p, _) in enumerate(results) if p.max(1).min() < 0.7]
        second = perspective(secondary, [group[i] for i in weak])
        for i, (q,) in zip(weak, second, strict=True):
            p = results[i][0]
            results[i] = (q, p) if q.max(1).mean() > p.max(1).mean() else (p, q)
        yield from results


def ensemble(network, rows):
    """Combine aligned probabilities by normalized geometric mean in bounded batches."""
    for start in range(0, len(rows), 6):
        inputs = []
        for row in rows[start : start + 6]:
            padded = np.pad(row, ((0, 0), (1, 1), (2, 2)), mode="edge")
            for x, y in ((2, 1), (0, 1), (4, 1), (2, 0), (2, 2)):
                inputs.append(padded[:, y : y + 24, x : x + 128])
        outputs = np.stack([p[0] for p in network.run(inputs)])
        probs = outputs.reshape(-1, 5, *outputs.shape[1:])
        logits = np.log(probs + 1e-10).mean(axis=1)
        pooled = np.exp(logits - logits.max(axis=-1, keepdims=True))
        for item in pooled / pooled.sum(axis=-1, keepdims=True):
            yield [item]


@lru_cache(maxsize=1)
def _retry_maps():
    yy, xx = np.indices((24, 128), dtype=np.float32)
    return [*_maps(), *((xx, (yy - 11.5) * scale + 11.5) for scale in (0.8, 1.2))]


def adaptive_rows(network, rows, threshold):
    """Run full geometric refinement only when at least one glyph is uncertain."""
    if not 0 < threshold <= 1:
        raise ValueError("early_exit must be in (0, 1]")
    for start in range(0, len(rows), 32):
        group = rows[start : start + 32]
        results = list(network.run(group))
        weak = [i for i, (p,) in enumerate(results) if p.max(-1).min() < threshold]
        if weak:
            retries = refine_rows(network, [group[i] for i in weak])
            for i, result in zip(weak, retries, strict=True):
                results[i] = result
        yield from results


def refine_rows(network, rows):
    """Recheck uncertain fixed-length rows with projective and vertical transforms."""
    import cv2

    maps = _retry_maps()
    for start in range(0, len(rows), 32):
        group = rows[start : start + 32]
        primary = list(perspective(network, group))
        weak = [i for i, (p,) in enumerate(primary) if p.max(-1).min() < 0.95]
        for offset in range(0, len(weak), 4):
            indices = weak[offset : offset + 4]
            variants = [
                cv2.remap(
                    group[i][0], u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
                )[None]
                for i in indices
                for u, v in maps
            ]
            retries = iter(ensemble(network, variants))
            for i in indices:
                candidates = np.stack(
                    [primary[i][0]] + [next(retries)[0] for _ in maps]
                )
                scores = np.log(candidates.max(-1) + 1e-10).mean(-1)
                primary[i] = [candidates[scores.argmax()]]
        yield from primary


def retry_original(network, crops, outputs):
    """Revisit weak predictions using the crop before contour correction."""
    import cv2

    results = list(outputs)
    indices = []
    rows = []
    for i, (crop, (p,)) in enumerate(zip(crops, results, strict=True)):
        if p.max(-1).min() >= 0.95:
            continue
        gray = np.asarray(crop.convert("L"))
        w = gray.shape[1]
        for left, right in ((0, 1), (0.08, 1), (0.05, 0.95)):
            region = gray[:, int(w * left) : int(w * right)]
            row = cv2.resize(region, (128, 24), interpolation=cv2.INTER_AREA).astype(
                np.float32
            )
            low, high = np.percentile(row, [5, 90])
            if high - low >= 25:
                indices.append(i)
                rows.append(np.clip((high - row) / (high - low), 0, 1)[None])
    for idx, (p,) in zip(indices, perspective(network, rows), strict=True):
        if p.max(-1).mean() > results[idx][0].max(-1).mean() + 0.01:
            results[idx] = [p]
    return iter(results)
