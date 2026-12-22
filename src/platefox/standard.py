"""Geometry and position-aware decoding for one-line UA registration crops."""

from functools import lru_cache

import numpy as np

from .geometry import order


def rectify(crop):
    """Find a bright plate quadrilateral inside a detector crop, if visible."""
    import cv2

    gray = np.asarray(crop.convert("L"))
    h, w = gray.shape
    if min(h, w) < 10:
        return None
    if w < 400:
        gray = cv2.resize(
            gray,
            (400, min(600, max(1, round(h * 400 / w)))),
            interpolation=cv2.INTER_CUBIC,
        )
    h, w = gray.shape
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    rgb = np.asarray(crop if crop.mode == "RGB" else crop.convert("RGB"))
    if rgb.shape[:2] != (h, w):
        rgb = cv2.resize(rgb, (w, h))
    # Saturation at zero preserves the positive blue-minus-red threshold.
    blue = cv2.subtract(cv2.extractChannel(rgb, 2), cv2.extractChannel(rgb, 0))
    cv2.bitwise_and(mask, cv2.compare(blue, 45, cv2.CMP_LE), dst=mask)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in sorted(contours, key=cv2.contourArea, reverse=True)[:3]:
        if cv2.contourArea(c) < 0.18 * h * w:
            continue
        hull = cv2.convexHull(c)
        for eps in (0.012, 0.02, 0.035):
            pts = cv2.approxPolyDP(hull, eps * cv2.arcLength(hull, True), True)
            if len(pts) != 4:
                continue
            try:
                corners = order(pts)
            except ValueError:
                continue
            if corners[1, 0] - corners[0, 0] < 0.55 * w:
                continue
            dst = np.float32([[0, 0], [383, 0], [383, 87], [0, 87]])
            return cv2.warpPerspective(
                gray, cv2.getPerspectiveTransform(corners, dst), (384, 88)
            )
    # A plate seen from the side is foreshortened: 2.3 still excludes two-row plates.
    return cv2.resize(gray, (384, 88)) if w > 2.3 * h else None


def sequence_tensor(crop):
    """Normalize the entire light field without extracting individual glyphs."""
    import cv2

    gray = rectify(crop)
    if gray is None:
        return None
    row = cv2.resize(gray, (128, 24), interpolation=cv2.INTER_AREA).astype(np.float32)
    low, high = np.percentile(row, [5, 90])
    if high - low < 25:
        return None
    return np.clip((high - row) / (high - low), 0, 1).astype(np.float32)[None]


def sequence_views(crop):
    """Normalize alternative whole-row alignments without segmenting glyphs."""
    import cv2

    row = sequence_tensor(crop)
    if row is None:
        return []
    xs, ys = _sampling_grid()
    return list(cv2.remap(row[0], xs, ys, cv2.INTER_LINEAR).reshape(-1, 1, 24, 128))


@lru_cache(maxsize=1)
def _sampling_grid():
    layouts = []
    for pitch, gap in ((16, 0), (14, 7), (13, 10), (13, 7)):
        centers = (
            64
            + (np.arange(8) - 3.5) * pitch
            + np.array([-gap, -gap, 0, 0, 0, 0, gap, gap])
        )
        layouts.append(
            np.interp(
                np.arange(128),
                np.arange(-8, 144, 16),
                np.r_[centers[0] - pitch, centers, centers[-1] + pitch],
            )
        )
    grid = np.asarray(layouts)[:, None, :] + np.arange(-6, 7, 2)[None, :, None]
    xs = np.repeat(grid.reshape(-1, 128), 24, axis=0).astype(np.float32)
    ys = np.tile(
        np.arange(24, dtype=np.float32)[:, None], (len(grid.reshape(-1, 128)), 128)
    )
    return xs, ys


def predict_sequence(crops, network):
    """Pool full-sequence probabilities across alignments by reading confidence."""
    from .ocr import decode

    if len(crops) > 8:
        return [
            prediction
            for i in range(0, len(crops), 8)
            for prediction in predict_sequence(crops[i : i + 8], network)
        ]
    groups = [sequence_views(crop) for crop in crops]
    flat = [view for group in groups for view in group]
    outputs = iter(network.run(flat)) if flat else iter(())
    result = []
    for group in groups:
        if not group:
            result.append(("", [], []))
            continue
        p = np.stack([next(outputs)[0] for _ in group])
        confidence = np.log(p.max(2)).mean(1)
        weights = np.exp(40 * (confidence - confidence.max()))
        result.append(
            decode(np.average(p, axis=0, weights=weights), network.cfg["alphabet"])
        )
    return result


def standard_tiles(crop):
    """Return exactly eight dark components or abstain on invalid geometry."""
    import cv2

    gray = rectify(crop)
    if gray is None:
        return []
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    mask[:3] = mask[-3:] = 0
    mask[:, :2] = mask[:, -2:] = 0
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    boxes = sorted(
        (int(x), int(y), int(w), int(h), i)
        for i, (x, y, w, h, area) in enumerate(stats)
        if i and 34 <= h <= 82 and 3 <= w <= 70 and area > 130
    )
    if len(boxes) != 8:
        return []
    gaps = np.diff([x + w / 2 for x, _, w, _, _ in boxes])
    if gaps.min() < 25 or gaps.max() > 80:
        return []
    return [
        cv2.resize(
            (labels[y : y + h, x : x + w] == i).astype(np.float32),
            (14, 20),
            interpolation=cv2.INTER_AREA,
        ).flatten()
        for x, y, w, h, i in boxes
    ]


def predict_standard(crops, network):
    """Batch isolated glyphs and restrict each position to letters or digits."""
    from .ocr import decode

    cfg = network.cfg
    groups = [standard_tiles(crop) for crop in crops]
    flat = [tile for group in groups for tile in group]
    outputs = iter(network.run(flat)) if flat else iter(())
    results = []
    for group in groups:
        if not group:
            results.append(("", [], []))
            continue
        probs = []
        for slot in cfg["slots"]:
            p = next(outputs)[0].copy()
            if slot == "L":
                p[cfg["letter_count"] :] = 0
            else:
                p[: cfg["letter_count"]] = 0
            probs.append(p / max(float(p.sum()), 1e-6))
        results.append(decode(probs, cfg["alphabet"]))
    return results
