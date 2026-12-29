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


def perspective(network, rows, first=None):
    """Retry uncertain rows with six projective warps and require a log-score gain.

    ``first`` may hold the ensemble() outputs of the same rows, so they are not computed again.
    """
    import cv2

    for start in range(0, len(rows), 32):
        group = rows[start : start + 32]
        results = list(ensemble(network, group)) if first is None else list(first[start : start + 32])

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


def retry_original(network, crops, outputs, *, trim_vertical=False, glyph_vote=False):
    """Revisit weak predictions using the crop before contour correction."""
    results = list(outputs)
    if len(crops) != len(results):
        raise ValueError("Expected one prediction per crop")
    for start in range(0, len(results), 32):
        _retry_batch(
            network,
            crops,
            results,
            start,
            min(start + 32, len(results)),
            trim_vertical,
            glyph_vote,
        )
    return iter(results)


def _retry_batch(network, crops, results, start, stop, trim_vertical, glyph_vote):
    """Reuse identical view predictions only within the same crop and batch."""
    import cv2

    gray = {}
    cache = {}
    horizontal = ((0, 1, 0), (0.08, 1, 0), (0.05, 0.95, 0))
    vertical = ((0, 1, 0), (0, 1, 0.09), (0, 1, 0.16))
    grid = tuple(
        (x, r, m)
        for x, r in ((0, 1), (0.08, 1), (0.05, 0.95), (0, 0.92))
        for m in (0, 0.09, 0.16)
    )

    def predict(views, threshold, vertical_pass=False):
        requests = {}
        pending = []
        rows = []
        for i in range(start, stop):
            if results[i][0].max(-1).min() >= threshold:
                continue
            if i not in gray:
                gray[i] = np.asarray(crops[i].convert("L"))
            image = gray[i]
            h, w = image.shape
            if vertical_pass and (h < 10 or (views is grid and w < 10)):
                continue
            requests[i] = []
            for left, right, margin in views:
                key = (
                    i,
                    int(h * margin),
                    int(h * (1 - margin)),
                    int(w * left),
                    int(w * right),
                )
                requests[i].append(key)
                if key in cache:
                    continue
                cache[key] = None
                _, y, b, x, r = key
                band = image[y:b, x:r]
                if not band.size:
                    continue
                row = cv2.resize(band, (128, 24), interpolation=cv2.INTER_AREA).astype(
                    np.float32
                )
                lo, hi = np.percentile(row, [5, 90])
                if hi - lo >= 25:
                    pending.append(key)
                    rows.append(np.clip((hi - row) / (hi - lo), 0, 1)[None])
        if rows:
            for key, (p,) in zip(pending, perspective(network, rows), strict=True):
                cache[key] = p
        for i, keys in requests.items():
            yield i, [cache[k] for k in keys if cache[k] is not None]

    for i, views in predict(horizontal, 0.95):
        for p in views:
            if p.max(-1).mean() > results[i][0].max(-1).mean() + 0.01:
                results[i] = [p]
    if trim_vertical:
        for i, views in predict(vertical, 0.99, True):
            if views:
                best = max(views, key=lambda p: p.max(-1).mean())
                if best.max(-1).mean() > results[i][0].max(-1).mean() + 0.01:
                    results[i] = [best]
        if glyph_vote:
            for i, views in predict(grid, 0.99, True):
                results[i] = [_confirmed_vote(results[i][0], views)]


def _confirmed_vote(primary, views):
    """Change uncertain glyphs only when most views confirm the complete text."""
    if len(views) < 7:
        return primary
    votes = np.stack(views)
    pooled = votes.mean(0)
    change = (pooled.max(-1) >= 0.6) & (pooled.argmax(-1) != primary.argmax(-1))
    if not change.any():
        return primary
    candidate = primary.copy()
    candidate[change] = pooled[change]
    support = (votes.argmax(-1) == candidate.argmax(-1)).all(1)
    return candidate if support.sum() > len(views) // 2 else primary
