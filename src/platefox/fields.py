"""Whole-field sampling for Ukrainian compact plates without glyph segmentation."""

import numpy as np


def fields(image):
    """Construct two- and three-row hypotheses from a rectified RGB crop."""
    import cv2

    rgb = np.asarray(image)
    if rgb.shape[:2] != (160, 240):
        rgb = cv2.resize(rgb, (240, 160), interpolation=cv2.INTER_LINEAR)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    blue = cv2.subtract(rgb[:, :36, 2], rgb[:, :36, 0]) > 38
    gray[:, :36][blue] = 255
    yield from _layouts(gray)


def _layouts(gray, three_only=False):
    import cv2

    from .preprocessing import BYTES

    lo, hi = _levels(gray[:, 35:225])
    # A table of the 256 possible values instead of the same formula for every pixel.
    ink = cv2.LUT(gray, np.clip((hi - BYTES) / max(25, hi - lo), 0, 1).astype(np.float32))
    layouts = (
        ((40, 2, 120, 77), (54, 68, 217, 158), (137, 2, 220, 77)),
        ((65, 0, 203, 53), (30, 48, 229, 109), (57, 105, 200, 160)),
    )
    for zones in layouts[int(three_only) :]:
        row = np.zeros((1, 24, 128), np.float32)
        for (x, y, r, b), (start, stop) in zip(
            zones, ((0, 34), (35, 94), (94, 128)), strict=True
        ):
            row[0, :, start:stop] = cv2.resize(
                ink[y:b, x:r], (stop - start, 24), interpolation=cv2.INTER_AREA
            )
        yield row


def _levels(gray):
    """Exact linearly interpolated percentiles for an 8-bit image."""
    import cv2

    cdf = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel().cumsum()
    ranks = (gray.size - 1) * np.array([0.06, 0.86])
    lower = ranks.astype(int)
    a = np.searchsorted(cdf, lower, side="right")
    b = np.searchsorted(cdf, lower + 1, side="right")
    return a + (b - a) * (ranks - lower)


def _poses(frame, detector, limited=False, *, extra_only=False):
    """Map compact proposals from transformed detector inputs to the original frame."""
    import cv2

    from .detector import PlateDetector
    from .types import Detection

    h, w = frame.shape[:2]
    inputs = []
    inverses = []
    transforms = (
        (1, 0),
        (0.75, 0),
        (0.5, 0),
        (1, -12),
        (1, 12),
        (0.75, -20),
        (0.75, 20),
        (1.2, 0),
    )
    if extra_only:
        transforms = (transforms[1], transforms[6])
    elif limited:
        transforms = tuple(transforms[i] for i in (0, 2, 3, 4, 5, 7))
    for scale, angle in transforms:
        m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale * 512 / max(h, w))
        m[:, 2] += [256 - w / 2, 256 - h / 2]
        inverses.append(cv2.invertAffineTransform(m))
        inputs.append(cv2.warpAffine(frame, m, (512, 512), borderValue=(114, 114, 114)))
    retry = PlateDetector(detector.net, 0.08, detector.iou)
    for group, m in zip(retry.detect_batch(inputs), inverses, strict=True):
        for d in group[:5]:
            x, y, r, b = d.bbox
            if d.corners is None or not 0.45 < (r - x) / (b - y) < 2.65:
                continue
            q = cv2.transform(np.float32(d.corners)[None], m)[0]
            if not np.isfinite(q).all():
                continue
            q = np.clip(q, [0, 0], [w, h])
            box = tuple(map(round, (*q.min(0), *q.max(0))))
            if min(box[2] - box[0], box[3] - box[1]) >= 20:
                yield Detection(box, d.confidence, q.tolist())


VARIANT_VIEWS = 34  # _variants: 17 warps x 2 layouts
ZOOM_VIEWS = 144  # _zoom_rows: 2 x 6 x 3 x 4 per crop
VOTE_VIEWS = 45  # _two_row_vote: 3 x 5 x 3 per crop


def _row_views(wide):
    return 135 if wide else 45  # _row_variants: 3 sources x transforms x 3 offsets


def spend(reader, views):
    """Charge retry views against the frame budget; False if the step would overflow it.

    reader._retry_left is None when retries are unbounded (the default).
    """
    left = getattr(reader, "_retry_left", None)
    if left is None:
        return True
    if views > left:
        return False
    reader._retry_left = left - views
    return True


def _variants(image):
    """Sample mild translations, scale, roll and horizontal slant."""
    import cv2

    for x, y, scale in (
        (0, 0, 1),
        (-6, 0, 1),
        (6, 0, 1),
        (0, 4, 1),
        (0, -4, 1),
        (0, 0, 0.92),
        (0, 0, 1.08),
    ):
        m = cv2.getRotationMatrix2D((120, 80), 0, scale)
        m[:, 2] += [x, y]
        yield from fields(
            cv2.warpAffine(image, m, (240, 160), borderMode=cv2.BORDER_REPLICATE)
        )
    for angle, shear, scale in (
        (0, 0.26, 1),
        (0, -0.26, 1),
        (8, 0, 1),
        (-8, 0, 1),
        (0, 0, 0.86),
        (0, 0, 1.14),
        (0, 0.48, 1),
        (0, -0.48, 1),
        (0, 0.14, 1),
        (0, -0.14, 1),
    ):
        m = cv2.getRotationMatrix2D((120, 80), angle, 1)
        m[0, 1] += shear
        m[0, 2] -= 80 * shear
        m[0, 0] = scale
        m[0, 2] += 120 * (1 - scale)
        yield from fields(
            cv2.warpAffine(image, m, (240, 160), borderMode=cv2.BORDER_REPLICATE)
        )


def combine(probabilities):
    """Mix the strongest reading with a confidence-weighted consensus."""
    scores = probabilities.max(-1).mean(-1)
    weights = np.exp(40 * (scores - scores.max())) * (scores > 0.6)
    if not weights.any():
        return None
    return 0.5 * (
        probabilities[scores.argmax()]
        + np.average(probabilities, axis=0, weights=weights)
    )


def _square(plate):
    x, y, r, b = plate.bbox
    return 0.65 <= (r - x) / max(1, b - y) <= 1.3


def _needs_retry(plate):
    return plate.recognition_confidence < 0.99 or (
        plate.recognition_confidence < 0.995 and _square(plate)
    )


def _prefer_field(old, candidate):
    """Give the whole-field reader a small margin on near-square layouts."""
    if not _needs_retry(old):
        return False
    if candidate.recognition_confidence > old.recognition_confidence:
        return True
    return (
        _square(old)
        and candidate.recognition_confidence >= 0.95
        and candidate.recognition_confidence + 0.02 >= old.recognition_confidence
    )


def recover_fields(reader, frame, output, start):
    """Retry a missing or ambiguous plate using only local PlateFox weights."""
    from time import perf_counter

    from .detector import iou
    from .ocr import decode
    from .stacked import compact_views
    from .types import PlateResult

    if output and not any(_needs_retry(p) for p in output):
        return
    if not isinstance(frame, np.ndarray):
        frame = np.ascontiguousarray(np.asarray(frame)[:, :, ::-1])
    candidates = []
    poses = _poses(frame, reader.detector, limited=reader.field_candidates is not None)
    cached = list(poses)
    poses = cached
    if reader.field_candidates is not None:
        poses = iter(
            sorted(poses, key=lambda d: -d.confidence)[: reader.field_candidates]
        )
    for d in poses:
        if reader.field_candidates is not None and any(
            p.recognition_confidence >= 0.97 and iou(p.bbox, d.bbox) >= 0.5
            for p in candidates
        ):
            continue
        if output and not any(
            _needs_retry(p) and iou(p.bbox, d.bbox) >= 0.5 for p in output
        ):
            continue
        if not spend(reader, VARIANT_VIEWS):
            break
        crop = reader.rectifier.crop(frame, d)
        image = crop.resize((240, 160))
        probs = [
            item[0] for item in reader.field_net.run(list(_variants(np.asarray(image))))
        ]
        chars = compact_views(image)
        if chars:
            outputs = reader.compact_net.run(chars)
            probs.append(max((o[0] for o in outputs), key=lambda p: p.max(-1).mean()))
        pooled = combine(np.stack(probs))
        if pooled is None:
            continue
        raw, scores, alts = decode(pooled, reader.field_net.cfg["alphabet"])
        conf = sum(scores) / len(scores)
        if conf < max(0.9, reader.threshold):
            continue
        text, country, kind = (
            reader.validator.validate(raw, scores, alts)
            if reader.validator
            else (raw, None, None)
        )
        candidates.append(
            PlateResult(
                text,
                raw,
                d.confidence * conf,
                d.confidence,
                conf,
                country,
                None,
                kind,
                d.bbox,
                d.corners,
                scores,
                alts,
                text != raw,
                (perf_counter() - start) * 1000,
                crop=np.asarray(crop)[:, :, ::-1].copy()
                if reader.return_crop
                else None,
            )
        )
    empty = not output
    updated = set()
    for candidate in sorted(candidates, key=lambda p: -p.recognition_confidence):
        if empty:
            if all(iou(old.bbox, candidate.bbox) < 0.35 for old in output):
                output.append(candidate)
        else:
            j = max(
                range(len(output)), key=lambda k: iou(output[k].bbox, candidate.bbox)
            )
            old = output[j]
            if (
                iou(old.bbox, candidate.bbox) >= 0.5
                and j not in updated
                and _prefer_field(old, candidate)
            ):
                output[j] = candidate
                updated.add(j)
    return cached


def _row_variants(image, wide=False):
    """Read three rows with local lighting correction, roll and vertical offsets."""
    import cv2

    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    for src in (
        gray,
        cv2.divide(gray, cv2.GaussianBlur(gray, (35, 35), 0), scale=170),
        cv2.addWeighted(gray, 2.5, cv2.GaussianBlur(gray, (11, 11), 2), -1.5, 0),
    ):
        transforms = ((0, 0), (-12, 0), (12, 0), (0, -0.4), (0, 0.4))
        if wide:
            transforms = tuple(
                (a, s) for a in (-14, -7, 0, 7, 14) for s in (-0.4, 0, 0.4)
            )
        for angle, shear in transforms:
            for y in (-8, 0, 8) if wide else (-7, 0, 7):
                m = cv2.getRotationMatrix2D((120, 80), angle, 1)
                m[0, 1] += shear
                m[0, 2] -= 80 * shear
                m[1, 2] += y
                plane = cv2.warpAffine(
                    src, m, (240, 160), borderMode=cv2.BORDER_REPLICATE
                )
                yield next(_layouts(plane, True))


def row_consensus(p):
    """Pool three most confident readings independently for each physical row."""
    if len(p) < 3:
        raise ValueError("Expected at least three hypotheses")
    scores = p.max(-1)
    parts = []
    for left, right in ((0, 2), (2, 6), (6, 8)):
        ranked = scores[:, left:right].mean(1).argsort()
        parts.append(p[ranked[-3:], left:right].mean(0))
    return np.concatenate(parts)


def recover_three_rows(reader, frame, output, start, cached=None):
    """Compare aligned crops for one near-square plate at a time."""
    from time import perf_counter

    from .detector import iou
    from .ocr import decode
    from .types import PlateResult

    if not isinstance(frame, np.ndarray):
        frame = np.ascontiguousarray(np.asarray(frame)[:, :, ::-1])
    if not output:
        candidate = _missing_rows(reader, frame, cached, start)
        if candidate is not None:
            output.append(candidate)
        return
    poses = None
    for index, old in enumerate(output):
        x, y, r, b = old.bbox
        aspect = (r - x) / max(1, b - y)
        limit = 1.6 if old.recognition_confidence < 0.9 else 1.2
        if not 0.55 < aspect <= limit or (
            old.recognition_confidence >= 0.99 and aspect > 0.8
        ):
            continue
        if poses is None:
            if (
                cached is not None
                and getattr(reader, "field_candidates", None) is not None
            ):
                cached = [*cached, *_poses(frame, reader.detector, extra_only=True)]
            poses = sorted(
                cached if cached is not None else _poses(frame, reader.detector),
                key=lambda d: -d.confidence,
            )
        group = [d for d in poses if iou(d.bbox, old.bbox) >= 0.4][:5]
        if not group or not spend(reader, len(group) * _row_views(aspect > 1.2)):
            continue
        crops = [reader.rectifier.crop(frame, d) for d in group]
        variants = [
            row
            for crop in crops
            for row in _row_variants(
                np.asarray(crop.resize((240, 160))), wide=aspect > 1.2
            )
        ]
        predictions = np.stack([item[0] for item in reader.field_net.run(variants)])
        pooled = row_consensus(predictions)
        if (
            old.recognition_confidence < 0.94
            and aspect <= 1.2
            and len(crops) >= 2
            and pooled.max(-1).mean() <= 0.94
            and spend(reader, len(crops) * ZOOM_VIEWS)
        ):
            zoom = _zoom_rows(reader.field_net, crops)
            if zoom is not None and zoom.max(-1).mean() > pooled.max(-1).mean():
                pooled = zoom
        raw, scores, alts = decode(pooled, reader.field_net.cfg["alphabet"])
        conf = sum(scores) / len(scores)
        if aspect > 1.2:
            # Require corroboration by separate crops before switching layouts.
            matches = (predictions.argmax(-1) == pooled.argmax(-1)).all(1)
            if matches.reshape(len(group), -1).any(1).sum() < 2:
                continue
        if conf <= max(0.94, old.recognition_confidence):
            continue
        text, country, kind = (
            reader.validator.validate(raw, scores, alts)
            if reader.validator
            else (raw, None, None)
        )
        if old.text != text and old.text not in alts:
            alts.insert(0, old.text)
        d = group[0]
        output[index] = PlateResult(
            text,
            raw,
            d.confidence * conf,
            d.confidence,
            conf,
            country,
            None,
            kind,
            d.bbox,
            d.corners,
            scores,
            alts,
            text != raw,
            (perf_counter() - start) * 1000,
            crop=np.asarray(crops[0])[:, :, ::-1].copy()
            if reader.return_crop
            else None,
        )


def _crop_vote(groups):
    """Count each rectification only once per complete OCR sequence."""
    votes = {}
    for index, p in enumerate(groups):
        scores = p.max(-1).mean(-1)
        for k in scores.argsort():
            if scores[k] >= 0.7:
                key = tuple(p[k].argmax(-1))
                votes.setdefault(key, {})[index] = (float(scores[k]), p[k])
    eligible = [v for v in votes.values() if len(v) >= 3]
    if not eligible:
        return None
    winner = max(eligible, key=lambda v: sum(s for s, _ in v.values()))
    return min(winner), np.mean([p for _, p in winner.values()], axis=0)


def _missing_rows(reader, frame, cached, start):
    """Recover a narrow plate only with agreement across overlapping crops."""
    from time import perf_counter

    from .detector import iou
    from .ocr import decode
    from .types import PlateResult

    if not cached:
        return None
    poses = list(cached)
    if max(d.confidence for d in poses) < 0.25:
        return None
    if reader.field_candidates is not None:
        poses.extend(_poses(frame, reader.detector, extra_only=True))
    poses.sort(key=lambda d: -d.confidence)
    tried = []
    for anchor in poses[:10]:
        x, y, r, b = anchor.bbox
        if anchor.confidence < 0.25 or r - x > 0.85 * (b - y):
            continue
        group = [d for d in poses if iou(anchor.bbox, d.bbox) >= 0.5][:8]
        if len(group) < 3 or any(iou(anchor.bbox, box) >= 0.5 for box in tried):
            continue
        if len(tried) >= 3:
            return None
        tried.append(anchor.bbox)
        crops = [reader.rectifier.crop(frame, d) for d in group]

        def predictions(crops):
            for crop in crops:
                rows = list(
                    _row_variants(np.asarray(crop.resize((240, 160))), wide=True)
                )
                yield np.stack([o[0] for o in reader.field_net.run(rows)])

        vote = None
        if anchor.confidence >= 0.4 and spend(reader, len(crops) * _row_views(True)):
            vote = _crop_vote(predictions(crops))
        if vote is None:
            vote = _two_row_vote(reader.field_net, crops, lambda n: spend(reader, n))
        if vote is not None:
            break
    else:
        return None
    index, pooled = vote
    raw, scores, alts = decode(pooled, reader.field_net.cfg["alphabet"])
    conf = sum(scores) / len(scores)
    if conf < max(0.85, reader.threshold):
        return None
    text, country, kind = (
        reader.validator.validate(raw, scores, alts)
        if reader.validator
        else (raw, None, None)
    )
    d = group[index]
    return PlateResult(
        text,
        raw,
        d.confidence * conf,
        d.confidence,
        conf,
        country,
        None,
        kind,
        d.bbox,
        d.corners,
        scores,
        alts,
        text != raw,
        (perf_counter() - start) * 1000,
        crop=np.asarray(crops[index])[:, :, ::-1].copy()
        if reader.return_crop
        else None,
    )


def _two_row_vote(net, crops, budget=lambda views: True):
    """Require a high-confidence anchor reading repeated on another crop."""
    import cv2

    best = None
    for crop in crops[:5]:
        if not budget(VOTE_VIEWS):
            return None
        image = np.asarray(crop.resize((240, 160)))
        rows = []
        for angle in (-8, 0, 8):
            for x in (-24, -12, 0, 12, 24):
                for y in (-12, 0, 12):
                    m = cv2.getRotationMatrix2D((120, 80), angle, 1)
                    m[:, 2] += [x, y]
                    plane = cv2.warpAffine(
                        image, m, (240, 160), borderMode=cv2.BORDER_REPLICATE
                    )
                    rows.append(next(fields(plane)))
        p = np.stack([o[0] for o in net.run(rows)])
        scores = p.max(-1).mean(1)
        if best is None:
            if scores.max() < 0.97:
                return None
            best = p[scores.argmax()]
        else:
            match = (p.argmax(-1) == best.argmax(-1)).all(1)
            if np.any(match & (scores >= 0.9)):
                return 0, (best + p[np.where(match, scores, -1).argmax()]) / 2
    return None


def _supported_rows(groups):
    """Vote by physical row, requiring the entire reading on two crops."""
    p = groups.reshape(-1, *groups.shape[-2:])
    target = np.empty(8, dtype=int)
    for span in ([0, 1, 6, 7], [2, 3, 4, 5]):
        row = p[:, span]
        strong = row[row.max(-1).mean(1) > 0.98]
        if len(strong) < 3:
            return None
        target[span] = strong.mean(0).argmax(-1)
    match = (groups.argmax(-1) == target).all(-1)
    scores = groups.max(-1).mean(-1)
    if (match & (scores >= 0.8)).any(1).sum() < 2:
        return None
    return p[np.where(match, scores, -1).argmax()]


def _zoom_rows(net, crops):
    """Resample narrow, uncertain two-line crops at several horizontal scales."""
    import cv2

    groups = []
    for crop in crops:
        image = np.asarray(crop.resize((240, 160)))
        rows = []
        for sharp in (0, 2):
            img = cv2.addWeighted(
                image, 1 + sharp, cv2.GaussianBlur(image, (13, 13), 3), -sharp, 0
            )
            for scale in (0.7, 0.75, 0.8, 0.85, 0.9, 0.95):
                for x in (-5, 0, 5):
                    for y in (-6, 0, 6, 12):
                        m = np.float32([[scale, 0, 120 * (1 - scale) - x], [0, 1, -y]])
                        view = cv2.warpAffine(
                            img,
                            m,
                            (240, 160),
                            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                            borderMode=cv2.BORDER_REPLICATE,
                        )
                        rows.append(next(fields(view)))
        groups.append(np.stack([o[0] for o in net.run(rows)]))
    return _supported_rows(np.stack(groups))
