"""Two-row Ukrainian 1995 plates: five digits above, two letters below.

Car plates have a flag and a region number at the lower left, so the letters stand to the right.
Tractor and trailer plates have cut lower corners and centered letters.
"""

import numpy as np

SIZE = (240, 160)
# Source boxes on a 240x160 plate: three digits, two digits, letters.
CAR = ((8, 8, 144, 76), (144, 8, 234, 76), (99, 82, 209, 150))
TRACTOR = ((12, 14, 148, 80), (148, 14, 240, 80), (70, 86, 178, 150))
# Their place in the 128x24 row of the one-row 1995 reader.
PLACES = ((17, 56), (63, 90), (91, 124))
# Shift and scale of the source boxes, plate fractions: x, y, width, height.
VIEWS = ((0, 0, 1, 1), (-.03, 0, 1, 1), (.03, 0, 1, 1), (0, -.04, 1, 1), (0, .04, 1, 1),
         (0, 0, .94, .94), (0, 0, 1.06, 1.06), (0, 0, .94, 1.06), (0, 0, 1.06, .94))


def normalize(gray, layout=CAR):
    """Resize a grayscale plate and turn it into ink from 0 to 1."""
    import cv2

    if gray.shape != (SIZE[1], SIZE[0]):
        gray = cv2.resize(gray, SIZE, interpolation=cv2.INTER_AREA)
    # What is behind the cut corners of a tractor plate must not set the contrast.
    low, high = np.percentile(gray[8:76 if layout is TRACTOR else 152, 12:228], [5, 90])
    return np.clip((high - gray.astype(np.float32)) / max(25, high - low), 0, 1)


def relay(ink, view=(0, 0, 1, 1), layout=CAR):
    """Lay both rows out as one 24x128 row, leaving out the flag and the region number."""
    import cv2

    dx, dy, sx, sy = view
    width, height = SIZE
    row = np.zeros((1, 24, 128), np.float32)
    for (x, y, r, b), (start, stop) in zip(layout, PLACES, strict=True):
        x, r = ((v - width / 2) * sx + width / 2 + dx * width for v in (x, r))
        y, b = ((v - height / 2) * sy + height / 2 + dy * height for v in (y, b))
        x, y = max(0, round(x)), max(0, round(y))
        r, b = min(width, round(r)), min(height, round(b))
        row[0, 1:23, start:stop] = cv2.resize(ink[y:b, x:r], (stop - start, 22), interpolation=cv2.INTER_AREA)
    return row


def read_square(network, crops, sure=.7, agree=.75):
    """Return (text, scores, alternatives) per crop, empty when the reading is not trusted.

    Every symbol of the pooled reading must reach ``sure`` and three of four shifted views must give
    the same text. If both plate layouts pass with different texts, there is no answer.
    """
    from .ocr import decode

    result: list[tuple] = []
    for crop in crops:
        gray = np.asarray(crop.convert("L"))
        rows = [relay(ink, view, layout) for layout in (CAR, TRACTOR)
                for ink in (normalize(gray, layout),) for view in VIEWS]
        outputs = np.stack([out[0] for out in network.run(rows)])
        found = []
        for views in np.split(outputs, 2):
            logits = np.log(views + 1e-6).mean(0)
            pooled = np.exp(logits - logits.max(-1, keepdims=True))
            pooled /= pooled.sum(-1, keepdims=True)
            same = (views.argmax(-1) == pooled.argmax(-1)).all(1).mean()
            if pooled.max(-1).min() >= sure and same >= agree:
                found.append(decode(pooled, network.cfg["alphabet"]))
        texts = {text for text, _, _ in found}
        result.append(max(found, key=lambda p: sum(p[1])) if len(texts) == 1 else ("", [], []))
    return result
