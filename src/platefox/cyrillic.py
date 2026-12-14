"""Experimental lower-row recognition for numeric-first Cyrillic plates."""

import math
import re

import numpy as np


def word_tiles(crop):
    """Segment a tightly cropped, dark-on-light Ukrainian word including detached marks."""
    import cv2

    gray = np.asarray(crop.convert("L"))
    h, w = gray.shape
    if h < 20 or w < h:
        return []
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    bodies = sorted(
        (int(x), int(y), int(a), int(b), i)
        for i, (x, y, a, b, area) in enumerate(stats)
        if i
        and 0.43 * h <= b <= 0.93 * h
        and 0.04 * h <= a <= 1.35 * b
        and area >= 0.08 * a * b
        and x > 0
        and x + a < w
    )
    if not 2 <= len(bodies) <= 8:
        return []
    baseline = np.median([y + b for _, y, _, b, _ in bodies])
    tiles = []
    for k, (x, y, a, b, i) in enumerate(bodies):
        if abs(y + b - baseline) > 0.18 * h:
            return []
        left = (bodies[k - 1][0] + bodies[k - 1][2] + x) / 2 if k else 0
        right = (x + a + bodies[k + 1][0]) / 2 if k + 1 < len(bodies) else w
        if left > x or right < x + a:
            return []
        members = [i]
        for j, (u, v, r, s, area) in enumerate(stats):
            if (
                j
                and left <= u + r / 2 < right
                and x - 0.18 * b <= u + r / 2 <= x + a + 0.18 * b
                and 0 <= y - v - s < 0.25 * b
                and s < 0.4 * b
                and r < b
                and area > 0.002 * b * b
            ):
                members.append(j)
        part = np.isin(labels, members).astype(np.float32)
        u, v, r, s = cv2.boundingRect(part.astype(np.uint8))
        glyph = part[v : v + s, u : u + r]
        # Normalize matching slab serifs around a single straight central stem.
        margin = s // 5
        if len(members) == 1 and margin and r < 0.6 * s:
            stem = glyph[margin:-margin]
            columns = np.flatnonzero(stem.any(axis=0))
            if (
                len(columns)
                and columns[-1] - columns[0] + 1 < 0.55 * r
                and abs(columns[0] + columns[-1] + 1 - r) < 0.15 * r
                and stem[:, columns[0] : columns[-1] + 1].mean() > 0.9
                and min(glyph[:margin].mean(1).max(), glyph[-margin:].mean(1).max())
                > 0.9
            ):
                glyph = stem[:, columns[0] : columns[-1] + 1]
        tiles.append(
            cv2.resize(glyph, (14, 20), interpolation=cv2.INTER_AREA).flatten()
        )
    return tiles


def lower_pair(crop):
    """Find two disconnected dark glyphs below the digit row and deskew them."""
    import cv2

    gray = np.asarray(crop.convert("L"))
    h, w = gray.shape
    if h < 40 or not 0.65 <= w / h <= 2.2:
        return []
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
    boxes = sorted(
        (int(x), int(y), int(a), int(b), i)
        for i, (x, y, a, b, area) in enumerate(stats)
        if i
        and y >= 0.43 * h
        and 0.19 * h < b < 0.49 * h
        and 0.03 * w < a < 0.42 * w
        and area > 0.09 * a * b
        and x > 0
        and x + a < w
        and y + b < h
    )
    if len(boxes) != 2:
        return []
    (x, y, a, b, _), (u, v, c, d, _) = boxes
    if x + a > u or min(b, d) < 0.65 * max(b, d) or not x < w / 2 < u + c:
        return []
    # Align cap tops. Descenders make the bottom edge unreliable.
    angle = round(math.degrees(math.atan2(v - y, u + c / 2 - x - a / 2)))
    if abs(angle) > 20:
        return []
    mat = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1)
    rotated = cv2.warpAffine(gray, mat, (w, h))
    _, ink = cv2.threshold(rotated, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink)
    tiles = []
    for x, y, a, b, i in boxes:
        cx, cy = mat @ [x + a / 2, y + b / 2, 1]
        matches = [
            j
            for j, (l, t, r, s, _) in enumerate(stats)
            if j and l <= cx < l + r and t <= cy < t + s and 0.65 * b < s < 1.35 * b
        ]
        if len(matches) != 1:
            return []
        j = matches[0]
        l, t, r, s, _ = stats[j]
        tile = (labels[t : t + s, l : l + r] == j).astype(np.float32)
        tiles.append(cv2.resize(tile, (14, 20), interpolation=cv2.INTER_AREA).flatten())
    return tiles


def read_suffixes(crops, predictions, network):
    """Retain complete Latin suffixes and recover malformed reads where possible."""
    inputs = []
    positions = []
    for i, (crop, (raw, _, _)) in enumerate(zip(crops, predictions, strict=True)):
        prefix = re.match(r"[0-9]{4,5}(?![0-9])", raw)
        if prefix and len(raw) - prefix.end() < 2:
            continue
        if prefix and (pair := lower_pair(crop)):
            inputs.extend(pair)
            positions.append((i, prefix.end()))
    if not inputs:
        return
    outputs = iter(network.run(inputs))
    alphabet = network.cfg["alphabet"]
    for i, n in positions:
        raw, scores, alts = predictions[i]
        probs = [next(outputs)[0] for _ in range(2)]
        text = raw[:n] + "".join(alphabet[p.argmax()] for p in probs)
        confidence = [float(p.max()) for p in probs]
        if text == raw:
            continue
        if min(confidence) < 0.5 or re.fullmatch("[A-Z]{2}", raw[n:]):
            predictions[i] = raw, scores, list(dict.fromkeys([*alts, text]))
        else:
            predictions[i] = (
                text,
                scores[:n] + confidence,
                list(dict.fromkeys([raw, *alts])),
            )
