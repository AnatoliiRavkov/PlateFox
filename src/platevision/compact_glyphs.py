"""Extract candidate glyphs for compact Ukrainian two- and three-row plates."""

import numpy as np


def glyph_rows(rgb):
    import cv2

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray[:, :36][cv2.subtract(rgb[:, :36, 2], rgb[:, :36, 0]) > 35] = 255
    normalized = cv2.divide(gray, cv2.GaussianBlur(gray, (35, 35), 0), scale=190)
    layouts = (
        ((0.27, 0.42, 0.68, 0.83), (0.32, 0.475, 0.63, 0.78)),
        ((0.435, 0.64), (0.28, 0.46, 0.64, 0.82), (0.425, 0.63)),
    )
    seen = set()
    masks = [
        cv2.threshold(src, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
        for src in (gray, normalized)
    ]
    masks.append(
        cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 41, 10
        )
    )
    for mask in masks:
        for layout in layouts:
            a = mask.copy()
            a[:, :27] = 0
            a[:, 234:] = 0
            a[:3] = 0
            a[157:] = 0
            for pos in range(1, len(layout)):
                y = int(160 * pos / len(layout))
                y = y - 10 + int(np.argmin(a[y - 10 : y + 11].sum(1)))
                a[y : y + 2] = 0
            stats = cv2.connectedComponentsWithStats(a)[2][1:]
            boxes = [
                (int(x), int(y), int(w), int(h))
                for x, y, w, h, area in stats
                if 3 <= w <= 61 and 16 <= h <= 85 and area >= 52 and w < 1.25 * h
            ]
            selected = []
            cost = 0.0
            for j, centers in enumerate(layout):
                cy = (j + 0.5) * 160 / len(layout)
                height = 54 if len(layout) == 2 else 36
                for cx in centers:

                    def penalty(b, cx=cx, cy=cy, height=height):
                        x, y, w, h = b
                        return (
                            abs(x + w / 2 - cx * 240) / 36
                            + abs(y + h / 2 - cy) / height
                            + abs(h - height) / height
                        )

                    if not boxes:
                        break
                    best = min(boxes, key=penalty)
                    if penalty(best) > 1.55:
                        break
                    selected.append(best)
                    cost += penalty(best)
                    boxes.remove(best)
            if len(selected) != 8 or tuple(selected) in seen:
                continue
            seen.add(tuple(selected))
            if len(layout) == 2:
                selected = selected[:2] + selected[4:] + selected[2:4]
            rows = []
            for x, y, w, h in selected:
                patch = gray[y : y + h, x : x + w]
                low, high = np.percentile(patch, [5, 90])
                ink = np.clip(
                    (high - patch.astype(np.float32)) / max(high - low, 25), 0, 1
                )
                if high - low < 20 or w < h * 0.27:
                    ink = a[y : y + h, x : x + w].astype(np.float32) / 255
                width = min(17, max(4, round(w * 21 / h)))
                row = np.zeros((1, 24, 20), np.float32)
                offset = (20 - width) // 2
                row[0, 2:22, offset : offset + width] = cv2.resize(
                    ink, (width, 20), interpolation=cv2.INTER_AREA
                )
                rows.append(row)
            yield cost, np.stack(rows)
