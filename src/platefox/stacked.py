"""Optional second pass for compact numeric-first Ukrainian plates."""

import re

from PIL import Image

from .types import Detection

_LAYOUT = re.compile(r"[0-9]{4,5}[A-ZА-ЯІЇЄҐ]{2}")


def join_rows(image: Image.Image) -> Image.Image:
    """Place the centered lower pair after the upper row at equal height."""
    w, h = image.size
    mid = h // 2
    lower = image.crop((w // 4, mid, 3 * w // 4, h))
    width = round(lower.width * mid / lower.height)
    result = Image.new("RGB", (w + width, mid))
    result.paste(image.crop((0, 0, w, mid)))
    result.paste(lower.resize((width, mid)), (w, 0))
    return result


def recover_rows(frames, tasks, crops, predictions, rectifier, ocr):
    """Retry compact boxes in one batch. Keep ambiguous reads as alternatives."""
    variants = []
    owners = []
    for i, ((index, det), crop, (raw, _, _)) in enumerate(
        zip(tasks, crops, predictions)
    ):
        w, h = crop.size
        if min(w, h) < 20 or not 0.65 <= w / h <= 2.2 or _LAYOUT.fullmatch(raw):
            continue
        if not re.match("[0-9]{4}", raw):
            continue
        regions = [(det, crop)]
        frame = frames[index]
        height = frame.height if isinstance(frame, Image.Image) else frame.shape[0]
        x, y, r, b = det.bbox
        if det.corners is None and b < height:
            bottom = min(height, b + round((b - y) * 0.35))
            expanded = Detection((x, y, r, bottom), det.confidence)
            regions.append((expanded, rectifier.crop(frame, expanded)))
        for box, region in regions:
            if box is not det:
                owners.append((i, box, region))
                variants.append(region)
            owners.append((i, box, region))
            variants.append(join_rows(region))
    if not variants:
        return
    candidates = {}
    for (i, box, region), pred in zip(
        owners, ocr.recognize_batch(variants), strict=True
    ):
        text, scores, _ = pred
        if not _LAYOUT.fullmatch(text) or not scores:
            continue
        if not predictions[i][0].startswith(text[:-2]):
            continue
        score = sum(scores) / len(scores)
        if score >= 0.8:
            candidates.setdefault(i, []).append((score, box, region, pred))
    for i, options in candidates.items():
        raw, scores, alts = predictions[i]
        choices = sorted({opt[3][0] for opt in options})
        if len(choices) > 1:
            predictions[i] = raw, scores, list(dict.fromkeys([*alts, *choices]))
            continue
        _, box, region, (text, new_scores, new_alts) = max(
            options, key=lambda item: item[0]
        )
        tasks[i] = tasks[i][0], box
        crops[i] = region
        predictions[i] = text, new_scores, list(dict.fromkeys([raw, *new_alts]))


def compact_views(crop):
    """Rebuild AA 1234 BB from two or three rows for the Ukrainian CNN."""
    import cv2
    import numpy as np

    gray = cv2.resize(np.asarray(crop.convert("L")), (240, 160))
    rgb = cv2.resize(np.asarray(crop.convert("RGB")), (240, 160)).astype(np.int16)
    gray[:, :36][rgb[:, :36, 2] - rgb[:, :36, 0] > 38] = 255
    if np.percentile(gray, 90) - np.percentile(gray, 5) < 25:
        return []
    views = []
    # Estimate character groups from the whole field, ignoring the blue band.
    seen = set()
    for image in (
        gray,
        cv2.divide(gray, cv2.GaussianBlur(gray, (31, 31), 0), scale=200),
    ):
        _, mask = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        stats = cv2.connectedComponentsWithStats(mask)[2][1:]
        boxes = [
            (int(x), int(y), int(w), int(h))
            for x, y, w, h, area in stats
            if 3 <= w <= 59 and 22 <= h <= 85 and area >= 75 and x + w / 2 > 32
        ]
        for counts in ((4, 4), (2, 4, 2)):
            groups = []
            for j, count in enumerate(counts):
                band = [
                    s
                    for s in boxes
                    if j <= (s[1] + s[3] / 2) * len(counts) / 160 < j + 1
                ]
                band.sort(key=lambda s: -s[3])
                if len(band) < count:
                    break
                groups.append(sorted(band[:count]))
            if len(groups) != len(counts):
                continue
            if len(groups) == 2:
                groups = [groups[0][:2], groups[1], groups[0][2:]]
            signature = tuple(box for group in groups for box in group)
            if signature in seen:
                continue
            seen.add(signature)
            row = np.zeros((1, 24, 128), np.float32)
            for group, positions in zip(groups, ((4, 20), (37, 51, 65, 79), (96, 112))):
                for (x, y, w, h), start in zip(group, positions):
                    if w < 0.32 * h:
                        pad = round((0.48 * h - w) / 2)
                        field = gray[y : y + h, max(0, x - pad) : x + w + pad]
                    else:
                        field = gray[y : y + h, x : x + w]
                    lo, hi = np.percentile(field, [5, 95])
                    ink = np.clip(
                        (hi - field.astype(np.float32)) / max(1, hi - lo), 0, 1
                    )
                    row[0, 3:21, start : start + 12] = cv2.resize(
                        ink, (12, 18), interpolation=cv2.INTER_AREA
                    )
            views.append(row)
    for layout in (
        [(38, 0, 129, 78), (35, 74, 229, 157), (128, 0, 234, 78)],
        [(17, 0, 123, 78), (24, 75, 218, 157), (123, 0, 225, 78)],
        [(44, 0, 202, 51), (21, 49, 228, 108), (42, 106, 204, 159)],
        [(45, 4, 132, 80), (48, 68, 230, 155), (132, 4, 231, 80)],
        [(33, 0, 132, 71), (42, 65, 220, 150), (132, 0, 231, 71)],
        [(42, 0, 195, 46), (30, 40, 228, 102), (43, 95, 208, 157)],
    ):
        pieces = []
        for (x, y, r, b), width in zip(layout, (29, 55, 29)):
            region = gray[y:b, x:r]
            _, mask = cv2.threshold(
                region, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
            )
            stats = cv2.connectedComponentsWithStats(mask)[2][1:]
            boxes = [
                s
                for s in stats
                if s[3] >= 0.38 * (b - y)
                and s[2] >= 4
                and s[2] < 0.65 * (r - x)
                and s[4] >= 65
            ]
            if not boxes:
                break
            left = min(s[0] for s in boxes)
            top = min(s[1] for s in boxes)
            right = max(s[0] + s[2] for s in boxes)
            bottom = max(s[1] + s[3] for s in boxes)
            field = region[top:bottom, left:right]
            lo, hi = np.percentile(field, [7, 90])
            if hi - lo < 20:
                break
            ink = np.clip((hi - field.astype(np.float32)) / (hi - lo), 0, 1)
            pieces.append(cv2.resize(ink, (width, 18), interpolation=cv2.INTER_AREA))
        if len(pieces) == 3:
            row = np.zeros((1, 24, 128), np.float32)
            for part, start in zip(pieces, (3, 37, 96)):
                row[0, 3:21, start : start + part.shape[1]] = part
            views.append(row)
    return views


def recover_compact(crops, predictions, network):
    """Batch the compact hypotheses and retain the most confident reading."""
    from .ocr import decode

    tasks = []
    for i, crop in enumerate(crops):
        w, h = crop.size
        if min(w, h) >= 20 and 0.65 <= w / h <= 2.3:
            tasks.extend((i, row) for row in compact_views(crop))
    for start in range(0, len(tasks), 64):
        group = tasks[start : start + 64]
        outputs = network.run([row for _, row in group])
        for (i, _), output in zip(group, outputs, strict=True):
            other = decode(output[0], network.cfg["alphabet"])
            scores = predictions[i][1]
            if sum(other[1]) / max(1, len(other[1])) > sum(scores) / max(
                1, len(scores)
            ):
                predictions[i] = other
